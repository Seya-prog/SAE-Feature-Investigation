"""Run frozen causal interventions for both SAE features and auto-export combined CSV/JSON results.

Protocol (loaded strictly from config/frozen_config.json):
- Loads frozen GPT-2 Small (TransformerBridge + compatibility mode) and frozen SAE
  (gpt2-small-res-jb at blocks.8.hook_resid_pre) on CPU with small batches (batch_size=4).
- Verifies SHA-256 of data/prompts.json against frozen_config.json.
- Runs each feature separately:
    * Dev prompts: baseline pass (recorded in combined export for completeness).
    * Test prompts (paired + unrelated):
        - baseline
        - no_change (verified <= noop_tolerance vs baseline)
        - ablate: h'[pos] = h[pos] - f_j(h[pos]) * d_j (preserves reconstruction error)
          + 3 norm-matched random-direction controls (seeds 0, 1, 2) whenever perturbation_norm > 0
        - steer_s: h'[pos] = h[pos] + s * d_j
          + 3 norm-matched random-direction controls (seeds 0, 1, 2)
        - steer_2s: h'[pos] = h[pos] + 2s * d_j
          + 3 norm-matched random-direction controls (seeds 0, 1, 2)
- Auto-exports:
    * results/combined_results.csv
    * results/combined_results.json
    * results/run_metadata.json (device, CPU threads, peak memory, runtime, verification stats)
"""

import csv
import hashlib
import json
import os
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from transformer_lens import TransformerBridge
from sae_lens import SAE

torch.set_grad_enabled(False)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "frozen_config.json"
PROMPTS_PATH = ROOT / "data" / "prompts.json"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def get_peak_rss_mb() -> float:
    # ru_maxrss is in kilobytes on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def load_model_and_sae():
    model = TransformerBridge.boot_transformers("gpt2", device="cpu")
    model.enable_compatibility_mode()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    sae_res = SAE.from_pretrained(
        release="gpt2-small-res-jb",
        sae_id="blocks.8.hook_resid_pre",
        device="cpu",
    )
    sae = sae_res[0] if isinstance(sae_res, tuple) else sae_res
    sae.eval()
    for p in sae.parameters():
        p.requires_grad_(False)
    return model, sae


def kl_base_intervened(logits_b: torch.Tensor, logits_i: torch.Tensor) -> float:
    # KL(p_base || p_intervened) in nats
    log_pb = F.log_softmax(logits_b.to(torch.float64), dim=-1)
    log_pi = F.log_softmax(logits_i.to(torch.float64), dim=-1)
    pb = log_pb.exp()
    val = (pb * (log_pb - log_pi)).sum(dim=-1).item()
    return max(0.0, float(val))


def build_padded_batch(model, prompt_records):
    toks_list = [model.to_tokens(r["prompt"])[0] for r in prompt_records]
    lengths = [len(t) for t in toks_list]
    for r, L in zip(prompt_records, lengths):
        assert L == r["token_count"], f"Token length mismatch for {r['prompt_id']}: {L} vs {r['token_count']}"
        assert L <= 64, f"Prompt > 64 tokens: {r['prompt_id']}"
    max_len = max(lengths)
    pad_id = model.tokenizer.eos_token_id
    batch = torch.full((len(prompt_records), max_len), pad_id, dtype=torch.long)
    for i, t in enumerate(toks_list):
        batch[i, : len(t)] = t
    positions = torch.tensor([r["intervention_position"] for r in prompt_records], dtype=torch.long)
    return batch, positions


def run_batch_with_deltas(model, batch_tokens, positions, hook_name, deltas=None, use_noop=False):
    """Run causal GPT-2 batch with optional per-item residual delta at exact intervention_position.

    Because GPT-2 attention is causal, right-padding tokens at indices > pos cannot attend
    backwards into indices <= pos, so logits and residual stream at `pos` are exact.
    """
    b_idx = torch.arange(batch_tokens.shape[0], dtype=torch.long)
    if deltas is None and not use_noop:
        logits, cache = model.run_with_cache(batch_tokens, names_filter=[hook_name])
        h_pos = cache[hook_name][b_idx, positions, :].clone()
        logits_pos = logits[b_idx, positions, :].clone()
        return logits_pos, h_pos

    def hook_fn(act, hook):
        if use_noop:
            return act.clone()
        out = act.clone()
        out[b_idx, positions, :] = out[b_idx, positions, :] + deltas
        return out

    logits = model.run_with_hooks(batch_tokens, fwd_hooks=[(hook_name, hook_fn)])
    logits_pos = logits[b_idx, positions, :].clone()
    return logits_pos, None


def make_random_unit_vectors(d_model: int, seeds):
    vecs = {}
    for seed in seeds:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        v = torch.randn((d_model,), generator=g, dtype=torch.float32)
        vecs[int(seed)] = v / v.norm()
    return vecs


def make_row(
    rec,
    latent_id,
    condition,
    condition_group,
    is_control,
    random_seed,
    activation,
    strength,
    perturbation_norm,
    resid_norm,
    logits_pos,
    base_logits_pos,
    model,
):
    t_id = rec["target_token_id"]
    c_id = rec["contrast_token_id"]
    score = float((logits_pos[t_id] - logits_pos[c_id]).item())
    base_score = float((base_logits_pos[t_id] - base_logits_pos[c_id]).item())
    delta_score = score - base_score

    top1_id = int(logits_pos.argmax().item())
    base_top1_id = int(base_logits_pos.argmax().item())
    top1_str = model.to_string(top1_id)
    top1_changed = bool(top1_id != base_top1_id)
    kl_val = 0.0 if condition == "baseline" else kl_base_intervened(base_logits_pos, logits_pos)
    max_abs_diff = float((logits_pos - base_logits_pos).abs().max().item())

    return {
        "feature_name": rec["feature_name"],
        "option_id": rec["option_id"],
        "latent_id": latent_id,
        "prompt_id": rec["prompt_id"],
        "split": rec["split"],
        "family": rec["family"],
        "pair_id": rec["pair_id"],
        "label": rec["label"],
        "token_count": rec["token_count"],
        "intervention_position": rec["intervention_position"],
        "intervention_token_str": rec["intervention_token_str"],
        "target_token_str": rec["target_token_str"],
        "target_token_id": t_id,
        "contrast_token_str": rec["contrast_token_str"],
        "contrast_token_id": c_id,
        "condition": condition,
        "condition_group": condition_group,
        "is_control": is_control,
        "random_seed": random_seed,
        "activation": round(float(activation), 6),
        "strength": round(float(strength), 6),
        "perturbation_norm": round(float(perturbation_norm), 6),
        "resid_norm": round(float(resid_norm), 6),
        "score": round(score, 6),
        "baseline_score": round(base_score, 6),
        "delta_score": round(delta_score, 6),
        "top1_token_id": top1_id,
        "top1_token_str": top1_str,
        "top1_changed": top1_changed,
        "kl_base_intervened": round(kl_val, 8),
        "max_abs_logit_diff_vs_baseline": round(max_abs_diff, 8),
    }


def run_feature(model, sae, feat_name, feat_cfg, feat_prompts, protocol_cfg, hook_name):
    latent_id = int(feat_cfg["latent_id"])
    s_val = float(feat_cfg["steering_strength_s"])
    two_s_val = float(feat_cfg["steering_strength_2s"])
    seeds = [int(x) for x in protocol_cfg["random_seeds"]]
    noop_tol = float(protocol_cfg["noop_tolerance_max_abs_logit_diff"])
    batch_size = int(protocol_cfg["batch_size"])

    d_j = sae.W_dec[latent_id].detach().clone()  # (d_model,)
    d_norm = float(d_j.norm().item())
    rand_units = make_random_unit_vectors(d_j.shape[0], seeds)

    rows = []
    max_noop_diff = 0.0

    # 1. Dev prompts: baseline pass only
    dev_prompts = [r for r in feat_prompts if r["split"] == "dev"]
    for start in range(0, len(dev_prompts), batch_size):
        chunk = dev_prompts[start : start + batch_size]
        batch_toks, positions = build_padded_batch(model, chunk)
        base_logits, h_pos = run_batch_with_deltas(model, batch_toks, positions, hook_name)
        f_pos = sae.encode(h_pos)[:, latent_id]
        h_norms = h_pos.norm(dim=-1)
        for i, rec in enumerate(chunk):
            rows.append(
                make_row(
                    rec, latent_id, "baseline", "baseline", False, None,
                    f_pos[i].item(), 0.0, 0.0, h_norms[i].item(),
                    base_logits[i], base_logits[i], model,
                )
            )

    # 2. Test prompts (paired + unrelated): full causal intervention protocol
    test_prompts = [r for r in feat_prompts if r["split"] == "test"]
    for start in range(0, len(test_prompts), batch_size):
        chunk = test_prompts[start : start + batch_size]
        B = len(chunk)
        batch_toks, positions = build_padded_batch(model, chunk)

        # Baseline
        base_logits, h_pos = run_batch_with_deltas(model, batch_toks, positions, hook_name)
        f_pos = sae.encode(h_pos)[:, latent_id]  # (B,)
        h_norms = h_pos.norm(dim=-1)

        # No-change hook check
        noop_logits, _ = run_batch_with_deltas(model, batch_toks, positions, hook_name, use_noop=True)
        chunk_noop_diff = float((noop_logits - base_logits).abs().max().item())
        max_noop_diff = max(max_noop_diff, chunk_noop_diff)
        assert chunk_noop_diff <= noop_tol, f"No-change hook exceeded tolerance: {chunk_noop_diff} > {noop_tol}"

        for i, rec in enumerate(chunk):
            rows.append(
                make_row(
                    rec, latent_id, "baseline", "baseline", False, None,
                    f_pos[i].item(), 0.0, 0.0, h_norms[i].item(),
                    base_logits[i], base_logits[i], model,
                )
            )
            rows.append(
                make_row(
                    rec, latent_id, "no_change", "no_change", False, None,
                    f_pos[i].item(), 0.0, 0.0, h_norms[i].item(),
                    noop_logits[i], base_logits[i], model,
                )
            )

        # Ablation: h' = h - f_j(h) * d_j (preserves reconstruction error)
        ablate_deltas = -(f_pos.unsqueeze(-1)) * d_j.unsqueeze(0)  # (B, d_model)
        ablate_norms = ablate_deltas.norm(dim=-1)  # (B,)
        ablate_logits, _ = run_batch_with_deltas(model, batch_toks, positions, hook_name, deltas=ablate_deltas)
        for i, rec in enumerate(chunk):
            rows.append(
                make_row(
                    rec, latent_id, "ablate", "ablate", False, None,
                    f_pos[i].item(), -f_pos[i].item(), ablate_norms[i].item(), h_norms[i].item(),
                    ablate_logits[i], base_logits[i], model,
                )
            )

        # Random-direction controls for NONZERO ablations (matching exact perturbation_norm)
        nonzero_indices = [i for i in range(B) if ablate_norms[i].item() > 0.0]
        if nonzero_indices:
            sub_toks = batch_toks[nonzero_indices]
            sub_pos = positions[nonzero_indices]
            sub_norms = ablate_norms[nonzero_indices]  # (K,)
            for seed in seeds:
                r_deltas = sub_norms.unsqueeze(-1) * rand_units[seed].unsqueeze(0)
                r_logits, _ = run_batch_with_deltas(model, sub_toks, sub_pos, hook_name, deltas=r_deltas)
                for j, i in enumerate(nonzero_indices):
                    rec = chunk[i]
                    rows.append(
                        make_row(
                            rec, latent_id, f"ablate_rand_seed{seed}", "ablate", True, seed,
                            f_pos[i].item(), -f_pos[i].item(), float(r_deltas[j].norm().item()), h_norms[i].item(),
                            r_logits[j], base_logits[i], model,
                        )
                    )

        # Steering at s and 2s (+ 3 norm-matched random-direction controls each)
        for cond_name, strength in [("steer_s", s_val), ("steer_2s", two_s_val)]:
            steer_vec = strength * d_j
            steer_norm = float(steer_vec.norm().item())
            steer_deltas = steer_vec.unsqueeze(0).expand(B, -1)
            s_logits, _ = run_batch_with_deltas(model, batch_toks, positions, hook_name, deltas=steer_deltas)
            for i, rec in enumerate(chunk):
                rows.append(
                    make_row(
                        rec, latent_id, cond_name, cond_name, False, None,
                        f_pos[i].item(), strength, steer_norm, h_norms[i].item(),
                        s_logits[i], base_logits[i], model,
                    )
                )

            for seed in seeds:
                r_vec = steer_norm * rand_units[seed]
                r_deltas = r_vec.unsqueeze(0).expand(B, -1)
                r_logits, _ = run_batch_with_deltas(model, batch_toks, positions, hook_name, deltas=r_deltas)
                r_norm_actual = float(r_vec.norm().item())
                for i, rec in enumerate(chunk):
                    rows.append(
                        make_row(
                            rec, latent_id, f"{cond_name}_rand_seed{seed}", cond_name, True, seed,
                            f_pos[i].item(), strength, r_norm_actual, h_norms[i].item(),
                            r_logits[i], base_logits[i], model,
                        )
                    )

    return rows, max_noop_diff


def main():
    t0 = time.perf_counter()
    frozen_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    prompts_text = PROMPTS_PATH.read_text(encoding="utf-8").strip()
    actual_sha = hashlib.sha256(prompts_text.encode("utf-8")).hexdigest()
    assert actual_sha == frozen_cfg["prompts_sha256"], (
        f"Prompts SHA-256 mismatch! Frozen={frozen_cfg['prompts_sha256']} vs actual={actual_sha}"
    )
    prompts = json.loads(prompts_text)

    t_load_start = time.perf_counter()
    model, sae = load_model_and_sae()
    t_load_sec = time.perf_counter() - t_load_start

    hook_name = frozen_cfg["sae"]["hook_name"]
    protocol_cfg = frozen_cfg["protocol"]
    all_rows = []
    noop_max_by_feature = {}
    feature_runtimes = {}

    # Run features separately
    for feat_name, feat_cfg in frozen_cfg["features"].items():
        tf0 = time.perf_counter()
        feat_prompts = [r for r in prompts if r["feature_name"] == feat_name]
        rows, max_noop = run_feature(model, sae, feat_name, feat_cfg, feat_prompts, protocol_cfg, hook_name)
        all_rows.extend(rows)
        noop_max_by_feature[feat_name] = max_noop
        feature_runtimes[feat_name] = round(time.perf_counter() - tf0, 3)
        print(f"Completed {feat_name} (latent {feat_cfg['latent_id']}): {len(rows)} rows, max_noop_diff={max_noop:.2e}, runtime={feature_runtimes[feat_name]:.2f}s")

    total_runtime = time.perf_counter() - t0

    # Export combined CSV
    csv_path = RESULTS_DIR / "combined_results.csv"
    fieldnames = list(all_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Export combined JSON
    json_path = RESULTS_DIR / "combined_results.json"
    combined_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "prompts_sha256": actual_sha,
        "frozen_config_utc": frozen_cfg["frozen_utc"],
        "row_count": len(all_rows),
        "rows": all_rows,
    }
    json_path.write_text(json.dumps(combined_payload, indent=2) + "\n", encoding="utf-8")

    # Export run metadata (device, CPU threads, peak memory, runtime)
    metadata = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "cpu_model": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "batch_size": protocol_cfg["batch_size"],
        "current_rss_mb": round(get_rss_mb(), 2),
        "peak_rss_mb": round(get_peak_rss_mb(), 2),
        "model_and_sae_load_seconds": round(t_load_sec, 3),
        "feature_runtimes_seconds": feature_runtimes,
        "total_runtime_seconds": round(total_runtime, 3),
        "noop_tolerance": protocol_cfg["noop_tolerance_max_abs_logit_diff"],
        "noop_max_abs_logit_diff": noop_max_by_feature,
        "total_result_rows": len(all_rows),
        "prompts_sha256": actual_sha,
        "versions": frozen_cfg["versions"],
    }
    (RESULTS_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(all_rows)} rows to {csv_path} and {json_path}")
    print(f"Runtime: {total_runtime:.2f}s | Peak RSS: {metadata['peak_rss_mb']:.1f} MB | Torch threads: {metadata['torch_num_threads']}")


if __name__ == "__main__":
    main()
