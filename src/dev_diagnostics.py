"""Deep development-only diagnostics for candidate latents in Option 1 (Negation) and Option 4 (Past vs Present).

Checks:
- Paired t-stat, win rate, active counts, and mean gap across all 24,576 latents.
- Direct unembedding alignment (d_j @ W_U) to distinguish concept-level vs single-token predictors.
- Confound probes (same meaning / different wording; similar wording / different meaning).
- Dev-only ablation & steering sweep to choose steering strength s > 0 before freezing.
"""

import os
import math
import torch
from transformer_lens import TransformerBridge
from sae_lens import SAE
from dev_explore import (
    load_model_and_sae,
    single_token_id,
    DEV_PAST_PRESENT,
    DEV_NEGATION_FALSETRUE,
    DEV_NEGATION_YESNO,
)

torch.set_grad_enabled(False)


def top_unembed_tokens(model, vec, k=8):
    # Project residual direction through W_U (no LN, standard direct logit attribution view)
    W_U = model.W_U  # (d_model, d_vocab)
    scores = vec @ W_U
    top_pos_v, top_pos_i = torch.topk(scores, k)
    top_neg_v, top_neg_i = torch.topk(-scores, k)
    pos_toks = [(model.to_string(i), round(v.item(), 2)) for v, i in zip(top_pos_v, top_pos_i)]
    neg_toks = [(model.to_string(i), round(-v.item(), 2)) for v, i in zip(top_neg_v, top_neg_i)]
    return pos_toks, neg_toks


def collect_acts_and_logits(model, sae, pairs, target_str, contrast_str):
    t_id = single_token_id(model, target_str)
    c_id = single_token_id(model, contrast_str)
    pos_acts, neg_acts, pos_diffs, neg_diffs = [], [], [], []
    for pid, pos_p, neg_p, fam in pairs:
        for label, prompt in [("pos", pos_p), ("neg", neg_p)]:
            toks = model.to_tokens(prompt)
            logits, cache = model.run_with_cache(toks, names_filter=["blocks.8.hook_resid_pre"])
            h_last = cache["blocks.8.hook_resid_pre"][0, -1]
            f_last = sae.encode(h_last.unsqueeze(0))[0]
            diff = (logits[0, -1, t_id] - logits[0, -1, c_id]).item()
            if label == "pos":
                pos_acts.append(f_last)
                pos_diffs.append(diff)
            else:
                neg_acts.append(f_last)
                neg_diffs.append(diff)
    return torch.stack(pos_acts), torch.stack(neg_acts), pos_diffs, neg_diffs, t_id, c_id


def rank_candidates(model, sae, name, pairs, target_str, contrast_str):
    pos_acts, neg_acts, pos_diffs, neg_diffs, t_id, c_id = collect_acts_and_logits(
        model, sae, pairs, target_str, contrast_str
    )
    diffs = pos_acts - neg_acts  # (10, d_sae)
    mean_d = diffs.mean(dim=0)
    std_d = diffs.std(dim=0, unbiased=True) + 1e-6
    t_stat = mean_d / (std_d / math.sqrt(len(pairs)))
    pos_cnt = (pos_acts > 0).sum(dim=0)
    neg_cnt = (neg_acts > 0).sum(dim=0)
    wins = (diffs > 0).sum(dim=0)

    # Filter: active in >= 6/10 positive prompts, mean_d > 0.3
    mask = (pos_cnt >= 6) & (mean_d > 0.3)
    score = torch.where(mask, t_stat, torch.tensor(-1e9))
    top_v, top_i = torch.topk(score, 10)

    print(f"\n================ {name}: Top 10 by paired t-stat (pos_cnt>=6, gap>0.3) ================")
    cands = []
    for idx, tv in zip(top_i.tolist(), top_v.tolist()):
        if tv < -1e8:
            continue
        cands.append(idx)
        pos_u, neg_u = top_unembed_tokens(model, sae.W_dec[idx], k=6)
        pa = [round(x, 2) for x in pos_acts[:, idx].tolist()]
        na = [round(x, 2) for x in neg_acts[:, idx].tolist()]
        print(f"Latent {idx:5d} | t={tv:5.2f} | gap={mean_d[idx]:.3f} | pos={pos_acts[:,idx].mean():.2f}({pos_cnt[idx].item()}/10) | neg={neg_acts[:,idx].mean():.2f}({neg_cnt[idx].item()}/10) | wins={wins[idx].item()}/10")
        print(f"   pos_acts: {pa}")
        print(f"   neg_acts: {na}")
        print(f"   W_U top+: {pos_u}")
        print(f"   W_U top-: {neg_u}")
    return cands, pos_acts, neg_acts, pos_diffs, neg_diffs, t_id, c_id


def dev_intervention_sweep(model, sae, latent_id, pairs, target_str, contrast_str, strengths):
    t_id = single_token_id(model, target_str)
    c_id = single_token_id(model, contrast_str)
    d_j = sae.W_dec[latent_id].clone()  # (d_model,)
    print(f"\n--- Dev intervention sweep: Latent {latent_id} ({target_str!r} - {contrast_str!r}) ---")
    # Compute baseline & acts
    base_pos, base_neg = [], []
    ablate_pos, ablate_neg = [], []
    steer_pos = {s: [] for s in strengths}
    steer_neg = {s: [] for s in strengths}
    act_pos, act_neg = [], []

    for pid, pos_p, neg_p, fam in pairs:
        for label, prompt in [("pos", pos_p), ("neg", neg_p)]:
            toks = model.to_tokens(prompt)
            logits_b, cache = model.run_with_cache(toks, names_filter=["blocks.8.hook_resid_pre"])
            h_last = cache["blocks.8.hook_resid_pre"][0, -1]
            f_val = sae.encode(h_last.unsqueeze(0))[0, latent_id].item()
            b_diff = (logits_b[0, -1, t_id] - logits_b[0, -1, c_id]).item()

            # Ablation: h' = h - f_j(h) d_j
            def ablate_hook(act, hook, f_v=f_val):
                act = act.clone()
                act[:, -1, :] = act[:, -1, :] - f_v * d_j
                return act

            logits_a = model.run_with_hooks(toks, fwd_hooks=[("blocks.8.hook_resid_pre", ablate_hook)])
            a_diff = (logits_a[0, -1, t_id] - logits_a[0, -1, c_id]).item() - b_diff

            if label == "pos":
                base_pos.append(b_diff)
                ablate_pos.append(a_diff)
                act_pos.append(f_val)
            else:
                base_neg.append(b_diff)
                ablate_neg.append(a_diff)
                act_neg.append(f_val)

            for s in strengths:
                def steer_hook(act, hook, sv=s):
                    act = act.clone()
                    act[:, -1, :] = act[:, -1, :] + sv * d_j
                    return act
                logits_s = model.run_with_hooks(toks, fwd_hooks=[("blocks.8.hook_resid_pre", steer_hook)])
                s_diff = (logits_s[0, -1, t_id] - logits_s[0, -1, c_id]).item() - b_diff
                if label == "pos":
                    steer_pos[s].append(s_diff)
                else:
                    steer_neg[s].append(s_diff)

    print(f"  Mean act: pos={sum(act_pos)/len(act_pos):.3f}, neg={sum(act_neg)/len(act_neg):.3f}")
    print(f"  Baseline: pos={sum(base_pos)/len(base_pos):+.3f}, neg={sum(base_neg)/len(base_neg):+.3f}")
    print(f"  Ablate Δ: pos={sum(ablate_pos)/len(ablate_pos):+.3f}, neg={sum(ablate_neg)/len(ablate_neg):+.3f}")
    for s in strengths:
        print(f"  Steer(s={s:4.1f}) Δ: pos={sum(steer_pos[s])/len(steer_pos[s]):+.3f}, neg={sum(steer_neg[s])/len(steer_neg[s]):+.3f}")


def probe_extra_confounds(model, sae, latents, probes, title):
    print(f"\n--- Extra Dev Confound Probes: {title} ---")
    for desc, prompt in probes:
        toks = model.to_tokens(prompt)
        _, cache = model.run_with_cache(toks, names_filter=["blocks.8.hook_resid_pre"])
        f = sae.encode(cache["blocks.8.hook_resid_pre"][0, -1].unsqueeze(0))[0]
        vals = " | ".join(f"L{lid}={f[lid].item():.2f}" for lid in latents)
        print(f"  [{desc:28s}] {vals} :: {prompt}")


def main():
    model, sae = load_model_and_sae()

    rank_candidates(model, sae, "OPT4_PAST_VS_PRESENT", DEV_PAST_PRESENT, " was", " is")
    rank_candidates(model, sae, "OPT1_NEGATION_FALSE_TRUE", DEV_NEGATION_FALSETRUE, " false", " true")
    rank_candidates(model, sae, "OPT1_NEGATION_NO_YES", DEV_NEGATION_YESNO, " no", " yes")

    # Probe extra confounds for Past vs Present
    past_probes = [
        ("same_meaning_year_1969", "In 1969, the lunar module"),
        ("same_meaning_decades_ago", "Decades ago, the old theater"),
        ("same_meaning_plural_were", "Yesterday, the two bridges"),
        ("same_meaning_had_verb", "Last year, the small clinic"),
        ("sim_word_used_to_present", "She is used to the noise, so the apartment"),
        ("sim_word_song_yesterday", 'The famous Beatles song "Yesterday"'),
        ("sim_word_was_concessive", "Although the hall was renovated in 1980, today it"),
        ("sim_word_past_participle", "The recently painted library"),
    ]
    probe_extra_confounds(model, sae, [1786, 5627, 6068, 11898, 19016], past_probes, "Past vs Present")

    # Probe extra confounds for Negation
    neg_probes = [
        ("neg_false_not", "The audit did not confirm the story, so the claim is"),
        ("neg_false_no_not", "The audit refuted the story, so the claim is"),
        ("neg_false_not_only_aff", "The audit not only confirmed the story but expanded it, so the claim is"),
        ("neg_false_double_neg", "The witness did not deny the story, so the claim is"),
        ("neg_yesno_not", "The board did not approve the grant, so the answer is"),
        ("neg_yesno_no_not", "The board rejected the grant, so the answer is"),
        ("neg_yesno_not_only_aff", "The board not only approved the grant but doubled it, so the answer is"),
        ("neg_other_ending_closed", "The gate is not open today; in fact, it is"),
        ("neg_other_ending_open", "The gate is definitely open today; in fact, it is"),
    ]
    probe_extra_confounds(model, sae, [3529, 3843, 15008, 23490, 20066, 20873, 14135], neg_probes, "Negation")

    # Dev intervention sweeps for top candidates
    dev_intervention_sweep(model, sae, 1786, DEV_PAST_PRESENT, " was", " is", [2.0, 4.0, 6.0, 8.0])
    dev_intervention_sweep(model, sae, 3529, DEV_NEGATION_FALSETRUE, " false", " true", [2.0, 4.0, 6.0, 8.0])
    dev_intervention_sweep(model, sae, 3843, DEV_NEGATION_FALSETRUE, " false", " true", [2.0, 4.0, 6.0, 8.0])
    dev_intervention_sweep(model, sae, 15008, DEV_NEGATION_YESNO, " no", " yes", [2.0, 4.0, 6.0, 8.0])


if __name__ == "__main__":
    main()
