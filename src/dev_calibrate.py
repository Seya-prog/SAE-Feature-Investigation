"""Dev-only steering strength calibration for Latent 1786 (Past vs Present) and Latent 3529 (Negation & Polarity).

Evaluates s in [4, 6, 8, 10, 12, 15] and 2s on DEV pairs vs norm-matched random controls (seed 0)
and measures KL(baseline || steered) on 5 dev-only unrelated prompts (not used in held-out test).
Also checks baseline activation percentiles / residual norms so s is well-motivated in units of ||h|| and f_j.
"""

import os
import torch
import torch.nn.functional as F
from dev_explore import load_model_and_sae, single_token_id, DEV_PAST_PRESENT, DEV_NEGATION_FALSETRUE

torch.set_grad_enabled(False)

DEV_CALIB_UNRELATED = [
    "Water boils at one hundred degrees Celsius at",
    "The Pacific Ocean covers roughly one third of",
    "To bake sourdough bread, start by mixing flour and",
    "Most domestic cats sleep between twelve and sixteen",
    "The violin has four strings tuned in perfect",
]


def kl_base_intervened(logits_b, logits_i):
    # KL(p_base || p_int) = sum p_base * (log p_base - log p_int)
    log_pb = F.log_softmax(logits_b, dim=-1)
    log_pi = F.log_softmax(logits_i, dim=-1)
    pb = log_pb.exp()
    return (pb * (log_pb - log_pi)).sum(dim=-1).item()


def calibrate_feature(model, sae, name, latent_id, pairs, target_str, contrast_str, strengths):
    t_id = single_token_id(model, target_str)
    c_id = single_token_id(model, contrast_str)
    d_j = sae.W_dec[latent_id].clone()
    d_norm = d_j.norm().item()

    # Fixed random unit vector (seed 0) for dev sanity comparison
    g = torch.Generator().manual_seed(0)
    rand_dir = torch.randn(d_j.shape, generator=g)
    rand_dir = rand_dir / rand_dir.norm() * d_norm

    h_norms = []
    pos_acts, neg_acts = [], []
    base_cache = []
    for pid, pos_p, neg_p, fam in pairs:
        for label, prompt in [("pos", pos_p), ("neg", neg_p)]:
            toks = model.to_tokens(prompt)
            logits_b, cache = model.run_with_cache(toks, names_filter=["blocks.8.hook_resid_pre"])
            h_last = cache["blocks.8.hook_resid_pre"][0, -1]
            h_norms.append(h_last.norm().item())
            f_val = sae.encode(h_last.unsqueeze(0))[0, latent_id].item()
            b_diff = (logits_b[0, -1, t_id] - logits_b[0, -1, c_id]).item()
            if label == "pos":
                pos_acts.append(f_val)
            else:
                neg_acts.append(f_val)
            base_cache.append((label, toks, b_diff, f_val))

    unrel_base = []
    for prompt in DEV_CALIB_UNRELATED:
        toks = model.to_tokens(prompt)
        logits_b, cache = model.run_with_cache(toks, names_filter=["blocks.8.hook_resid_pre"])
        h_last = cache["blocks.8.hook_resid_pre"][0, -1]
        f_val = sae.encode(h_last.unsqueeze(0))[0, latent_id].item()
        unrel_base.append((toks, logits_b[0, -1], f_val))

    mean_h_norm = sum(h_norms) / len(h_norms)
    print(f"\n================ CALIBRATION: {name} (Latent {latent_id}, ||d_j||={d_norm:.4f}, mean ||h||={mean_h_norm:.2f}) ================")
    print(f"Dev pos_act: mean={sum(pos_acts)/len(pos_acts):.3f}, max={max(pos_acts):.3f}, min={min(pos_acts):.3f}")
    print(f"Dev neg_act: mean={sum(neg_acts)/len(neg_acts):.3f}, max={max(neg_acts):.3f}")
    print(f"Dev unrel_act: {[round(x[2], 3) for x in unrel_base]}")

    for s in strengths:
        pos_d, neg_d, pos_r, neg_r = [], [], [], []
        for label, toks, b_diff, f_val in base_cache:
            def hook_s(act, hook, v=s * d_j):
                act = act.clone()
                act[:, -1, :] = act[:, -1, :] + v
                return act
            def hook_r(act, hook, v=s * rand_dir):
                act = act.clone()
                act[:, -1, :] = act[:, -1, :] + v
                return act
            ls = model.run_with_hooks(toks, fwd_hooks=[("blocks.8.hook_resid_pre", hook_s)])
            lr = model.run_with_hooks(toks, fwd_hooks=[("blocks.8.hook_resid_pre", hook_r)])
            ds = (ls[0, -1, t_id] - ls[0, -1, c_id]).item() - b_diff
            dr = (lr[0, -1, t_id] - lr[0, -1, c_id]).item() - b_diff
            if label == "pos":
                pos_d.append(ds)
                pos_r.append(dr)
            else:
                neg_d.append(ds)
                neg_r.append(dr)

        # Unrelated KL & top-1 flip count
        kls, flips = [], 0
        for toks, lb, _ in unrel_base:
            def hook_s(act, hook, v=s * d_j):
                act = act.clone()
                act[:, -1, :] = act[:, -1, :] + v
                return act
            ls = model.run_with_hooks(toks, fwd_hooks=[("blocks.8.hook_resid_pre", hook_s)])[0, -1]
            kls.append(kl_base_intervened(lb, ls))
            if lb.argmax().item() != ls.argmax().item():
                flips += 1
        print(
            f"  s={s:5.1f} (||Δ||/||h||={s*d_norm/mean_h_norm:.3f}) | "
            f"steer Δ: pos={sum(pos_d)/len(pos_d):+.3f}, neg={sum(neg_d)/len(neg_d):+.3f} | "
            f"rand Δ: pos={sum(pos_r)/len(pos_r):+.3f}, neg={sum(neg_r)/len(neg_r):+.3f} | "
            f"unrel KL={sum(kls)/len(kls):.4f} (flips {flips}/5)"
        )


def main():
    model, sae = load_model_and_sae()
    calibrate_feature(model, sae, "PAST_VS_PRESENT", 1786, DEV_PAST_PRESENT, " was", " is", [6.0, 10.0, 12.0, 15.0, 20.0, 24.0, 30.0])
    calibrate_feature(model, sae, "NEGATION_POLARITY", 3529, DEV_NEGATION_FALSETRUE, " false", " true", [6.0, 10.0, 12.0, 15.0, 20.0, 24.0, 30.0])


if __name__ == "__main__":
    main()
