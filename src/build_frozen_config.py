"""Build and freeze experiment configuration, prompt datasets, and dev-only candidate log.

IMPORTANT METHODOLOGICAL GUARANTEE:
This script NEVER runs model forward passes on held-out test or held-out unrelated prompts.
It only uses the tokenizer on test/unrelated prompts to verify:
  - token length <= 64
  - single-token target/contrast IDs
  - zero duplicate prompts across splits
  - exact intervention position index (seq_len - 1, last token before scored token)
All candidate latent selection, confound probing, and steering strength calibration occur
strictly on development data.
"""

import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch
import transformers
import transformer_lens
import sae_lens
from transformer_lens import TransformerBridge
from sae_lens import SAE

torch.set_grad_enabled(False)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CONFIG_DIR = ROOT / "config"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# PROMPT DEFINITIONS (50 prompts per feature: 10 dev pairs, 10 test pairs, 10 unrelated)
# ============================================================================

PAST_VS_PRESENT_DEV = [
    ("pp_dev_01", "dev_adverbial", "Yesterday afternoon, the main library", "Right now, the main library"),
    ("pp_dev_02", "dev_adverbial", "Last winter, the mountain road", "Currently, the mountain road"),
    ("pp_dev_03", "dev_adverbial", "Two decades ago, the central market", "At this moment, the central market"),
    ("pp_dev_04", "dev_adverbial", "Earlier this morning, the train station", "Right now, the train station"),
    ("pp_dev_05", "dev_adverbial", "In 1994, the old harbor", "Today, the old harbor"),
    ("pp_dev_06", "dev_clause_verb", "After the storm passed, the coastal highway", "While the storm passes, the coastal highway"),
    ("pp_dev_07", "dev_clause_verb", "When the concert ended, the auditorium", "While the concert continues, the auditorium"),
    ("pp_dev_08", "dev_clause_verb", "Once the factory closed, the nearby village", "Now that the factory operates, the nearby village"),
    ("pp_dev_09", "dev_paraphrase_confound", "Formerly, the stone bridge", "Presently, the stone bridge"),
    ("pp_dev_10", "dev_scope_confound", "Although it is busy today, last Sunday the museum", "Although it was built in 1920, right now the museum"),
]

# Held-out test split: 2 families of 5 pairs each.
# Family 1 (test_in_dist_temporal): familiar temporal adverbials / clauses / scope confound, fresh entities.
# Family 2 (test_novel_backshift): NOVEL construction absent from dev (sequence-of-tenses backshifting
#   after a reporting/attitude verb, with zero temporal adverbials or temporal conjunctions).
PAST_VS_PRESENT_TEST = [
    ("pp_test_01", "test_in_dist_temporal", "Last autumn, the wooden pier", "Right now, the wooden pier"),
    ("pp_test_02", "test_in_dist_temporal", "Three centuries ago, the northern fortress", "At present, the northern fortress"),
    ("pp_test_03", "test_in_dist_temporal", "In 1978, the regional airport", "Currently, the regional airport"),
    ("pp_test_04", "test_in_dist_temporal", "After the flood subsided, the river valley", "While the flood subsides, the river valley"),
    ("pp_test_05", "test_in_dist_temporal", "Although the roof is leaking today, last month the chapel", "Although the roof was patched in 1985, today the chapel"),
    ("pp_test_06", "test_novel_backshift", "The curator recalled that the marble statue", "The curator confirms that the marble statue"),
    ("pp_test_07", "test_novel_backshift", "The pilot noticed that the eastern runway", "The pilot observes that the eastern runway"),
    ("pp_test_08", "test_novel_backshift", "The surveyor reported that the iron tower", "The surveyor explains that the iron tower"),
    ("pp_test_09", "test_novel_backshift", "The historian wrote that the coastal abbey", "The historian notes that the coastal abbey"),
    ("pp_test_10", "test_novel_backshift", "The inspector discovered that the backup generator", "The inspector certifies that the backup generator"),
]

NEGATION_POLARITY_DEV = [
    ("np_dev_01", "dev_explicit_not", "The witness did not confirm the rumor, so the claim is", "The witness did confirm the rumor, so the claim is"),
    ("np_dev_02", "dev_explicit_not", "The lab report does not support the story, so the claim is", "The lab report does support the story, so the claim is"),
    ("np_dev_03", "dev_explicit_not", "The evidence cannot prove the allegation, so the claim is", "The evidence can prove the allegation, so the claim is"),
    ("np_dev_04", "dev_contraction", "The records don't match the statement, so the claim is", "The records do match the statement, so the claim is"),
    ("np_dev_05", "dev_contraction", "The audit didn't verify the figure, so the claim is", "The audit did verify the figure, so the claim is"),
    ("np_dev_06", "dev_never", "The archive never recorded the event, so the claim is", "The archive clearly recorded the event, so the claim is"),
    ("np_dev_07", "dev_lexical_paraphrase", "The study refuted the hypothesis, so the claim is", "The study confirmed the hypothesis, so the claim is"),
    ("np_dev_08", "dev_lexical_paraphrase", "The review disproved the theory, so the claim is", "The review validated the theory, so the claim is"),
    ("np_dev_09", "dev_lexical_paraphrase", "The witness denied the accusation, so the claim is", "The witness verified the accusation, so the claim is"),
    ("np_dev_10", "dev_scope_confound", "The report is not merely weak but fabricated, so the claim is", "The report is not merely plausible but proven, so the claim is"),
]

# Held-out test split: 2 families of 5 pairs each.
# Family 1 (test_in_dist_explicit): familiar explicit negation / contraction / never / scope confound, fresh entities.
# Family 2 (test_novel_implicit): NOVEL construction absent from dev (fronted prepositional/participial
#   absence/contrast constructions with zero "not", "n't", "never", and without ", so the claim is").
NEGATION_POLARITY_TEST = [
    ("np_test_01", "test_in_dist_explicit", "The chemist did not replicate the finding, so the claim is", "The chemist did replicate the finding, so the claim is"),
    ("np_test_02", "test_in_dist_explicit", "The sensor does not detect the signal, so the claim is", "The sensor does detect the signal, so the claim is"),
    ("np_test_03", "test_in_dist_explicit", "The blueprint doesn't match the measurements, so the claim is", "The blueprint does match the measurements, so the claim is"),
    ("np_test_04", "test_in_dist_explicit", "The registry never listed the patent, so the claim is", "The registry clearly listed the patent, so the claim is"),
    ("np_test_05", "test_in_dist_explicit", "The memo is not only flawed but forged, so the claim is", "The memo is not only accurate but verified, so the claim is"),
    ("np_test_06", "test_novel_implicit", "Without any supporting evidence in the file, the allegation is", "With overwhelming supporting evidence in the file, the allegation is"),
    ("np_test_07", "test_novel_implicit", "Contrary to the leaked document, the headline is", "Consistent with the leaked document, the headline is"),
    ("np_test_08", "test_novel_implicit", "In the absence of witness testimony, the accusation is", "In the presence of witness testimony, the accusation is"),
    ("np_test_09", "test_novel_implicit", "Far from matching the ledger entries, the balance statement is", "Exactly matching the ledger entries, the balance statement is"),
    ("np_test_10", "test_novel_implicit", "Lacking any corroboration from the logs, the narrative is", "Backed by full corroboration from the logs, the narrative is"),
]

SHARED_UNRELATED_TEST = [
    ("unrel_01", "The recipe calls for two cups of warm"),
    ("unrel_02", "Mount Everest sits along the border between Nepal and"),
    ("unrel_03", "A standard piano keyboard contains eighty-eight black and"),
    ("unrel_04", "Copper wires conduct electricity efficiently because of their"),
    ("unrel_05", "To sharpen a kitchen knife, hold the blade at"),
    ("unrel_06", "Honeybees communicate the direction of nearby flowers through"),
    ("unrel_07", "The library catalog organizes books by author, title, and"),
    ("unrel_08", "Photosynthesis converts sunlight, water, and carbon dioxide into"),
    ("unrel_09", "Most commercial airplanes cruise at an altitude of about"),
    ("unrel_10", "Chess players typically begin the opening phase by controlling"),
]

# Extra dev-only diagnostic confound probes (used strictly for interpretation & screening log, never test)
DEV_EXTRA_CONFOUND_PROBES = {
    "past_vs_present": [
        ("same_meaning_year_1969", "same_meaning_different_wording", "In 1969, the lunar module"),
        ("same_meaning_decades_ago", "same_meaning_different_wording", "Decades ago, the old theater"),
        ("same_meaning_plural_were", "same_meaning_different_wording", "Yesterday, the two bridges"),
        ("sim_word_used_to_present", "similar_wording_different_meaning", "She is used to the noise, so the apartment"),
        ("sim_word_song_yesterday", "similar_wording_different_meaning", 'The famous Beatles song "Yesterday"'),
        ("sim_word_was_concessive", "similar_wording_different_meaning", "Although the hall was renovated in 1980, today it"),
        ("sim_word_past_participle", "similar_wording_different_meaning", "The recently painted library"),
    ],
    "negation_polarity": [
        ("same_meaning_refuted", "same_meaning_different_wording", "The audit refuted the story, so the claim is"),
        ("same_meaning_different_ending", "same_meaning_different_wording", "The gate is not open today; in fact, it is"),
        ("control_affirmative_ending", "affirmative_control", "The gate is definitely open today; in fact, it is"),
        ("sim_word_not_only_aff", "similar_wording_different_meaning", "The audit not only confirmed the story but expanded it, so the claim is"),
        ("sim_word_double_neg", "similar_wording_different_meaning", "The witness did not deny the story, so the claim is"),
    ],
}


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


def single_token_id(model, text: str) -> int:
    toks = model.to_tokens(text, prepend_bos=False)[0]
    assert len(toks) == 1, f"Expected single token for {text!r}, got {toks.tolist()}"
    return int(toks[0].item())


def top_unembed_tokens(model, vec, k=6):
    scores = vec @ model.W_U
    pv, pi = torch.topk(scores, k)
    nv, ni = torch.topk(-scores, k)
    return (
        [(model.to_string(i), round(v.item(), 3)) for v, i in zip(pv, pi)],
        [(model.to_string(i), round(-v.item(), 3)) for v, i in zip(nv, ni)],
    )


def build_prompt_records(model, feature_name, option_id, dev_pairs, test_pairs, target_str, contrast_str):
    t_id = single_token_id(model, target_str)
    c_id = single_token_id(model, contrast_str)
    records = []

    def add_record(prompt_id, split, family, pair_id, label, prompt):
        toks = model.to_tokens(prompt)[0]
        str_toks = model.to_str_tokens(toks)
        n_toks = int(len(toks))
        assert n_toks <= 64, f"Prompt exceeds 64 tokens ({n_toks}): {prompt}"
        pos = n_toks - 1  # last token before scored next token
        records.append({
            "feature_name": feature_name,
            "option_id": option_id,
            "prompt_id": prompt_id,
            "split": split,
            "family": family,
            "pair_id": pair_id,
            "label": label,
            "prompt": prompt,
            "token_count": n_toks,
            "intervention_position": pos,
            "intervention_token_str": str_toks[pos],
            "target_token_str": target_str,
            "target_token_id": t_id,
            "contrast_token_str": contrast_str,
            "contrast_token_id": c_id,
        })

    for pid, fam, pos_p, neg_p in dev_pairs:
        add_record(f"{pid}_pos", "dev", fam, pid, "positive", pos_p)
        add_record(f"{pid}_neg", "dev", fam, pid, "negative", neg_p)

    for pid, fam, pos_p, neg_p in test_pairs:
        add_record(f"{pid}_pos", "test", fam, pid, "positive", pos_p)
        add_record(f"{pid}_neg", "test", fam, pid, "negative", neg_p)

    for uid, up in SHARED_UNRELATED_TEST:
        add_record(f"{feature_name}_{uid}", "test", "unrelated", uid, "unrelated", up)

    # Verify zero duplicates across all prompts for this feature
    seen = set()
    for r in records:
        norm_p = r["prompt"].strip().lower()
        assert norm_p not in seen, f"Duplicate prompt detected in {feature_name}: {r['prompt']!r}"
        seen.add(norm_p)

    return records, t_id, c_id


def run_dev_screening_log(model, sae, feature_name, dev_pairs, chosen_latent, target_str, contrast_str):
    t_id = single_token_id(model, target_str)
    c_id = single_token_id(model, contrast_str)
    pos_acts, neg_acts = [], []
    per_prompt_dev = []
    for pid, fam, pos_p, neg_p in dev_pairs:
        for label, prompt in [("positive", pos_p), ("negative", neg_p)]:
            toks = model.to_tokens(prompt)
            logits, cache = model.run_with_cache(toks, names_filter=["blocks.8.hook_resid_pre"])
            h_last = cache["blocks.8.hook_resid_pre"][0, -1]
            f_last = sae.encode(h_last.unsqueeze(0))[0]
            score = (logits[0, -1, t_id] - logits[0, -1, c_id]).item()
            per_prompt_dev.append({
                "pair_id": pid,
                "family": fam,
                "label": label,
                "prompt": prompt,
                "baseline_logit_diff": round(score, 4),
                "chosen_latent_activation": round(f_last[chosen_latent].item(), 4),
                "resid_norm": round(h_last.norm().item(), 4),
            })
            if label == "positive":
                pos_acts.append(f_last)
            else:
                neg_acts.append(f_last)

    pos_acts = torch.stack(pos_acts)
    neg_acts = torch.stack(neg_acts)
    diffs = pos_acts - neg_acts
    mean_d = diffs.mean(dim=0)
    std_d = diffs.std(dim=0, unbiased=True) + 1e-6
    t_stat = mean_d / (std_d / math.sqrt(len(dev_pairs)))
    pos_cnt = (pos_acts > 0).sum(dim=0)
    neg_cnt = (neg_acts > 0).sum(dim=0)
    wins = (diffs > 0).sum(dim=0)

    mask = (pos_cnt >= 6) & (mean_d > 0.3)
    top_v, top_i = torch.topk(torch.where(mask, t_stat, torch.tensor(-1e9)), 8)
    top_candidates = []
    for idx, tv in zip(top_i.tolist(), top_v.tolist()):
        if tv < -1e8:
            continue
        pos_u, neg_u = top_unembed_tokens(model, sae.W_dec[idx], k=5)
        top_candidates.append({
            "latent_id": int(idx),
            "selected": bool(idx == chosen_latent),
            "paired_t_stat": round(tv, 3),
            "mean_gap": round(mean_d[idx].item(), 4),
            "pos_mean_act": round(pos_acts[:, idx].mean().item(), 4),
            "neg_mean_act": round(neg_acts[:, idx].mean().item(), 4),
            "pos_active_count": int(pos_cnt[idx].item()),
            "neg_active_count": int(neg_cnt[idx].item()),
            "pair_win_count": int(wins[idx].item()),
            "top_unembed_pos": pos_u,
            "top_unembed_neg": neg_u,
        })

    # Extra dev confound probes
    confound_results = []
    for probe_id, confound_type, prompt in DEV_EXTRA_CONFOUND_PROBES[feature_name]:
        toks = model.to_tokens(prompt)
        logits, cache = model.run_with_cache(toks, names_filter=["blocks.8.hook_resid_pre"])
        h_last = cache["blocks.8.hook_resid_pre"][0, -1]
        f_val = sae.encode(h_last.unsqueeze(0))[0, chosen_latent].item()
        score = (logits[0, -1, t_id] - logits[0, -1, c_id]).item()
        confound_results.append({
            "probe_id": probe_id,
            "confound_type": confound_type,
            "prompt": prompt,
            "chosen_latent_activation": round(f_val, 4),
            "baseline_logit_diff": round(score, 4),
        })

    # Check cosine similarities of random control unit vectors (seeds 0, 1, 2) with d_j
    d_j = sae.W_dec[chosen_latent]
    d_unit = d_j / d_j.norm()
    rand_cos = {}
    for seed in [0, 1, 2]:
        g = torch.Generator(device="cpu").manual_seed(seed)
        u = torch.randn(d_j.shape, generator=g)
        u = u / u.norm()
        rand_cos[str(seed)] = round(torch.dot(d_unit, u).item(), 5)

    return {
        "chosen_latent_id": chosen_latent,
        "decoder_norm": round(d_j.norm().item(), 6),
        "mean_dev_resid_norm": round(sum(r["resid_norm"] for r in per_prompt_dev) / len(per_prompt_dev), 4),
        "random_control_cosines_with_decoder": rand_cos,
        "top_dev_candidates": top_candidates,
        "dev_prompt_activations": per_prompt_dev,
        "dev_extra_confound_probes": confound_results,
    }


def main():
    model, sae = load_model_and_sae()

    pp_records, pp_t, pp_c = build_prompt_records(
        model, "past_vs_present", 4, PAST_VS_PRESENT_DEV, PAST_VS_PRESENT_TEST, " was", " is"
    )
    np_records, np_t, np_c = build_prompt_records(
        model, "negation_polarity", 1, NEGATION_POLARITY_DEV, NEGATION_POLARITY_TEST, " false", " true"
    )

    all_records = pp_records + np_records
    # Cross-feature duplicate check (excluding intentionally shared unrelated prompts)
    non_unrel = [r["prompt"].strip().lower() for r in all_records if r["label"] != "unrelated"]
    assert len(non_unrel) == len(set(non_unrel)), "Duplicate non-unrelated prompt found across features!"
    assert len(pp_records) == 50 and len(np_records) == 50

    prompts_json_path = DATA_DIR / "prompts.json"
    prompts_csv_path = DATA_DIR / "prompts.csv"
    prompts_json_text = json.dumps(all_records, indent=2)
    prompts_json_path.write_text(prompts_json_text + "\n", encoding="utf-8")
    prompts_sha256 = hashlib.sha256(prompts_json_text.encode("utf-8")).hexdigest()

    with prompts_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
        writer.writeheader()
        writer.writerows(all_records)

    # Dev-only candidate screening log
    candidate_log = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Strictly development-split screening log; zero held-out test prompts were evaluated here.",
        "model_id": "gpt2",
        "sae_release": "gpt2-small-res-jb",
        "sae_id": "blocks.8.hook_resid_pre",
        "features": {
            "past_vs_present": run_dev_screening_log(
                model, sae, "past_vs_present", PAST_VS_PRESENT_DEV, 1786, " was", " is"
            ),
            "negation_polarity": run_dev_screening_log(
                model, sae, "negation_polarity", NEGATION_POLARITY_DEV, 3529, " false", " true"
            ),
        },
    }
    (DATA_DIR / "candidate_log.json").write_text(json.dumps(candidate_log, indent=2) + "\n", encoding="utf-8")

    # Frozen config saved BEFORE any held-out test runs
    frozen_config = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "prompts_file": "data/prompts.json",
        "prompts_sha256": prompts_sha256,
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformer_lens": importlib.metadata.version("transformer-lens"),
            "sae_lens": importlib.metadata.version("sae-lens"),
            "transformers": importlib.metadata.version("transformers"),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": importlib.metadata.version("matplotlib"),
        },
        "model": {
            "name": "gpt2",
            "canonical_name": "gpt2-small",
            "loader": "TransformerBridge.boot_transformers('gpt2', device='cpu') + enable_compatibility_mode()",
            "frozen_weights": True,
            "prepend_bos": True,
            "max_prompt_tokens": 64,
        },
        "sae": {
            "release": "gpt2-small-res-jb",
            "sae_id": "blocks.8.hook_resid_pre",
            "hook_name": "blocks.8.hook_resid_pre",
            "d_in": int(sae.W_dec.shape[1]),
            "d_sae": int(sae.W_dec.shape[0]),
            "frozen_weights": True,
        },
        "protocol": {
            "position_rule": "last_token_before_scored (index = seq_len - 1)",
            "preserve_reconstruction_error": True,
            "ablation_formula": "h'[pos] = h[pos] - f_j(h[pos]) * d_j",
            "steering_formula": "h'[pos] = h[pos] + s * d_j",
            "random_control_formula": "h'[pos] = h[pos] + ||delta||_2 * u_seed, u_seed ~ N(0, I)/||.||_2",
            "random_seeds": [0, 1, 2],
            "noop_tolerance_max_abs_logit_diff": 1e-5,
            "batch_size": 4,
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 42,
        },
        "features": {
            "past_vs_present": {
                "option_id": 4,
                "option_name": "Past versus present language",
                "latent_id": 1786,
                "target_token_str": " was",
                "target_token_id": pp_t,
                "contrast_token_str": " is",
                "contrast_token_id": pp_c,
                "steering_strength_s": 12.0,
                "steering_strength_2s": 24.0,
                "strength_rationale": "Chosen on dev data as ~10% of dev mean ||h|| (119.6) and ~1.3x dev max activation (9.16), yielding clear steering over random controls while keeping dev-calibration unrelated KL < 0.03 at 2s.",
                "competing_hypotheses": {
                    "H1_general_tense_frame": "Latent 1786 tracks an active clause-level past-time grammatical/narrative frame at the subject position, generalizing to sequence-of-tenses backshifting without temporal adverbials and suppressing past words embedded inside present main clauses.",
                    "H2_surface_adverb_cue": "Latent 1786 primarily detects explicit temporal-setting adverbials/conjunctions ('Yesterday', 'Last winter', 'In 1994', 'After...') rather than grammatical tense state in general.",
                    "distinguishing_prediction": "Under H1, Latent 1786 activates cleanly on held-out Test Family 2 (reporting-verb backshifting with zero temporal adverbials) and shifts 'was' - 'is' causally under ablation/steering above norm-matched random controls; under H2, activation collapses on Test Family 2.",
                },
            },
            "negation_polarity": {
                "option_id": 1,
                "option_name": "Negation and claim polarity",
                "latent_id": 3529,
                "target_token_str": " false",
                "target_token_id": np_t,
                "contrast_token_str": " true",
                "contrast_token_id": np_c,
                "steering_strength_s": 10.0,
                "steering_strength_2s": 20.0,
                "strength_rationale": "Chosen on dev data as ~10% of dev mean ||h|| (99.0) and ~2.7x dev max activation (3.73), yielding strong directional shift on affirmative prompts over random controls while keeping dev-calibration unrelated KL < 0.03 at 2s.",
                "competing_hypotheses": {
                    "H1_claim_polarity_semantics": "Latent 3529 represents negative/refuted claim polarity independently of explicit negation tokens, so it should remain active on implicit/prepositional negation without 'not'/'never'/'n't' (Test Family 2) and resist non-negating 'not only...but' scope confounds.",
                    "H2_explicit_negation_contrast_cue": "Latent 3529 primarily tracks explicit negation or contrastive-correction cues ('not', 'n't', 'never', 'instead/merely') rather than general claim falsity, so it should fire strongly on Test Family 1 (explicit negation) but weaken or vanish on Test Family 2 (implicit/prepositional negation without explicit negation words).",
                    "distinguishing_prediction": "Under H1, Latent 3529 activates comparably on Test Family 2 (implicit prepositional/participial negation) and Test Family 1 (explicit negation); under H2, activation drops sharply on Test Family 2 despite strong intended polarity contrast, and causal ablation effects on 'false' - 'true' may remain small if polarity reasoning relies on distributed circuits.",
                },
            },
        },
    }
    (CONFIG_DIR / "frozen_config.json").write_text(json.dumps(frozen_config, indent=2) + "\n", encoding="utf-8")
    print("Frozen config, prompts.json, prompts.csv, and candidate_log.json written successfully!")
    print(f"Total prompts: {len(all_records)} (50 per feature), prompts_sha256={prompts_sha256[:16]}...")


if __name__ == "__main__":
    main()
