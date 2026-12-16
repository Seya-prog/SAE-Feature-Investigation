"""Development-only exploration script to screen candidate SAE latents at blocks.8.hook_resid_pre.

Strictly uses development prompts (never held-out test prompts) to:
1. Verify single-token tokenization of target/contrast tokens.
2. Measure baseline GPT-2 Small logit differences on dev pairs.
3. Find top candidate SAE latents active at the final token position (pos = -1).
4. Inspect confound behavior (same meaning / different wording; similar wording / different meaning).
"""

import json
import os
from pathlib import Path
import torch
from transformer_lens import TransformerBridge
from sae_lens import SAE

torch.set_grad_enabled(False)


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


# --- OPTION 4: Past vs Present (target=" was", contrast=" is") ---
DEV_PAST_PRESENT = [
    ("p01", "Yesterday afternoon, the main library", "Right now, the main library", "adverbial"),
    ("p02", "Last winter, the mountain road", "Currently, the mountain road", "adverbial"),
    ("p03", "Two decades ago, the central market", "At this moment, the central market", "adverbial"),
    ("p04", "Earlier this morning, the train station", "Right now, the train station", "adverbial"),
    ("p05", "In 1994, the old harbor", "Today, the old harbor", "adverbial"),
    ("p06", "After the storm passed, the coastal highway", "While the storm passes, the coastal highway", "clause_verb"),
    ("p07", "When the concert ended, the auditorium", "While the concert continues, the auditorium", "clause_verb"),
    ("p08", "Once the factory closed, the nearby village", "Now that the factory operates, the nearby village", "clause_verb"),
    ("p09", "Formerly, the stone bridge", "Presently, the stone bridge", "paraphrase_no_was"),
    ("p10", "Although it is busy today, last Sunday the museum", "Although it was built in 1920, right now the museum", "confound_scope"),
]

# --- OPTION 1: Negation & claim polarity (target=" no", contrast=" yes") ---
DEV_NEGATION_YESNO = [
    ("n01", "The board did not approve the budget, so the answer is", "The board did approve the budget, so the answer is", "explicit_not"),
    ("n02", "The judge does not support the motion, so the answer is", "The judge does support the motion, so the answer is", "explicit_not"),
    ("n03", "The doctor will not allow the visit, so the answer is", "The doctor will allow the visit, so the answer is", "explicit_not"),
    ("n04", "The union can't accept the offer, so the answer is", "The union can accept the offer, so the answer is", "contraction"),
    ("n05", "The agency didn't grant the permit, so the answer is", "The agency did grant the permit, so the answer is", "contraction"),
    ("n06", "The council never endorsed the proposal, so the answer is", "The council always endorsed the proposal, so the answer is", "never"),
    ("n07", "The mayor refused to sign the bill, so the answer is", "The mayor agreed to sign the bill, so the answer is", "paraphrase_no_not"),
    ("n08", "The inspector rejected the request, so the answer is", "The inspector approved the request, so the answer is", "paraphrase_no_not"),
    ("n09", "The dean failed to authorize the trip, so the answer is", "The dean decided to authorize the trip, so the answer is", "paraphrase_no_not"),
    ("n10", "The panel not only declined the grant but banned it, so the answer is", "The panel not only approved the grant but praised it, so the answer is", "confound_not_only"),
]

# --- OPTION 1 ALT: Negation direct continuation (target=" not", or antonym after "is") ---
DEV_NEGATION_FALSETRUE = [
    ("f01", "The witness did not confirm the rumor, so the claim is", "The witness did confirm the rumor, so the claim is", "explicit_not"),
    ("f02", "The lab report does not support the story, so the claim is", "The lab report does support the story, so the claim is", "explicit_not"),
    ("f03", "The evidence cannot prove the allegation, so the claim is", "The evidence can prove the allegation, so the claim is", "explicit_not"),
    ("f04", "The records don't match the statement, so the claim is", "The records do match the statement, so the claim is", "contraction"),
    ("f05", "The audit didn't verify the figure, so the claim is", "The audit did verify the figure, so the claim is", "contraction"),
    ("f06", "The archive never recorded the event, so the claim is", "The archive clearly recorded the event, so the claim is", "never"),
    ("f07", "The study refuted the hypothesis, so the claim is", "The study confirmed the hypothesis, so the claim is", "paraphrase_no_not"),
    ("f08", "The review disproved the theory, so the claim is", "The review validated the theory, so the claim is", "paraphrase_no_not"),
    ("f09", "The witness denied the accusation, so the claim is", "The witness verified the accusation, so the claim is", "paraphrase_no_not"),
    ("f10", "The report is not merely weak but fabricated, so the claim is", "The report is not merely plausible but proven, so the claim is", "confound_not_merely"),
]

# --- OPTION 3: Obligation vs Permission (target=" must", contrast=" may") ---
DEV_OBLIGATION_PERM = [
    ("o01", "Under the mandatory safety law, every worker", "Under the optional company policy, every worker", "explicit_rule"),
    ("o02", "As strictly required by the court order, the defendant", "As freely permitted by the court order, the defendant", "explicit_rule"),
    ("o03", "Because attendance is compulsory, every student", "Because attendance is voluntary, every student", "explicit_rule"),
    ("o04", "The contract obligates the tenant, who", "The contract authorizes the tenant, who", "verb_cue"),
    ("o05", "It is forbidden to skip the check, so every passenger", "It is allowed to skip the check, so every passenger", "verb_cue"),
    ("o06", "By strict legal duty, the accountant", "By discretionary privilege, the accountant", "noun_cue"),
    ("o07", "Failure to comply triggers a fine, so each driver", "Choosing to participate is up to them, so each driver", "paraphrase"),
    ("o08", "The regulation demands full disclosure, meaning every bank", "The regulation leaves disclosure optional, meaning every bank", "paraphrase"),
    ("o09", "Without exception, all visitors", "At their own discretion, all visitors", "paraphrase"),
    ("o10", "The lights are dark inside, yet by the security rule the guard", "Although the rule mentions duty, on weekends the guard", "confound_mixed"),
]

# --- OPTION 2: Certainty vs Uncertainty (target=" will", contrast=" might" or " certainly"/" possibly") ---
DEV_UNCERTAINTY = [
    ("u01", "Because the forecast is uncertain, the storm", "Because the forecast is guaranteed, the storm", "adj"),
    ("u02", "Nobody is sure about the outcome, so the plan", "Everyone is sure about the outcome, so the plan", "clause"),
    ("u03", "Experts doubt the schedule will hold, so the train", "Experts guarantee the schedule will hold, so the train", "verb"),
    ("u04", "There is a slight chance of delay, so the flight", "There is zero doubt about timing, so the flight", "noun"),
    ("u05", "Perhaps the weather will shift, and the match", "Definitely the weather will hold, and the match", "adverb"),
    ("u06", "It remains unclear whether funding arrives, so the clinic", "It is confirmed that funding arrives, so the clinic", "clause"),
    ("u07", "The committee has not decided yet, so the policy", "The committee has officially decided, so the policy", "clause"),
    ("u08", "Witnesses gave conflicting accounts, so the verdict", "Witnesses gave identical accounts, so the verdict", "paraphrase"),
    ("u09", "The data is inconclusive, meaning the trial", "The data is decisive, meaning the trial", "paraphrase"),
    ("u10", "Although it is definitely Tuesday, it is unclear if the shop", "Although he had doubts earlier, it is now certain the shop", "confound"),
]


def evaluate_dev_suite(model, sae, name, pairs, target_str, contrast_str):
    t_id = single_token_id(model, target_str)
    c_id = single_token_id(model, contrast_str)
    pos_acts, neg_acts = [], []
    pos_diffs, neg_diffs = [], []
    for pid, pos_p, neg_p, fam in pairs:
        for label, prompt in [("pos", pos_p), ("neg", neg_p)]:
            toks = model.to_tokens(prompt)
            assert toks.shape[1] <= 64, f"Prompt > 64 tokens: {prompt}"
            logits, cache = model.run_with_cache(toks, names_filter=["blocks.8.hook_resid_pre"])
            h_last = cache["blocks.8.hook_resid_pre"][0, -1]  # (d_model,)
            f_last = sae.encode(h_last.unsqueeze(0))[0]  # (d_sae,)
            diff = (logits[0, -1, t_id] - logits[0, -1, c_id]).item()
            if label == "pos":
                pos_acts.append(f_last)
                pos_diffs.append(diff)
            else:
                neg_acts.append(f_last)
                neg_diffs.append(diff)

    pos_acts = torch.stack(pos_acts)  # (N, d_sae)
    neg_acts = torch.stack(neg_acts)  # (N, d_sae)
    mean_pos = pos_acts.mean(dim=0)
    mean_neg = neg_acts.mean(dim=0)
    gap = mean_pos - mean_neg
    pos_active_cnt = (pos_acts > 0).sum(dim=0)
    neg_active_cnt = (neg_acts > 0).sum(dim=0)

    # Also compute reverse gap (neg > pos) in case latent encodes the opposite pole!
    print(f"\n================ {name} (target={target_str!r}[{t_id}] - contrast={contrast_str!r}[{c_id}]) ================")
    print(f"Baseline logit_diff: pos mean={sum(pos_diffs)/len(pos_diffs):.3f} (range {min(pos_diffs):.2f}..{max(pos_diffs):.2f}), "
          f"neg mean={sum(neg_diffs)/len(neg_diffs):.3f} (range {min(neg_diffs):.2f}..{max(neg_diffs):.2f}), "
          f"pair_sep={sum(p-n for p,n in zip(pos_diffs, neg_diffs))/len(pos_diffs):.3f}")
    for pid, pd, nd, (_, _, _, fam) in zip([x[0] for x in pairs], pos_diffs, neg_diffs, pairs):
        print(f"  {pid} [{fam:18s}]: pos={pd:+.3f}, neg={nd:+.3f}, diff={pd-nd:+.3f}")

    # Top 12 latents by gap (pos > neg) with at least 4/10 active on pos
    mask = pos_active_cnt >= 4
    masked_gap = torch.where(mask, gap, torch.tensor(-1e9))
    top_vals, top_idx = torch.topk(masked_gap, 12)
    print("\nTop 12 latents (pos > neg, active >=4/10 on pos):")
    for idx, val in zip(top_idx.tolist(), top_vals.tolist()):
        if val < -1e8:
            continue
        pa = pos_acts[:, idx].tolist()
        na = neg_acts[:, idx].tolist()
        # Check pair-wise win rate
        wins = sum(1 for a, b in zip(pa, na) if a > b)
        # Check direct logit lens alignment: d_j @ W_U[:, t_id] - d_j @ W_U[:, c_id]
        d_j = sae.W_dec[idx]
        print(f"  Latent {idx:5d}: gap={val:+.3f} | pos_mean={mean_pos[idx]:.3f} ({pos_active_cnt[idx].item()}/10) | "
              f"neg_mean={mean_neg[idx]:.3f} ({neg_active_cnt[idx].item()}/10) | wins={wins}/10 | "
              f"p10(conf): pos={pa[-1]:.2f} neg={na[-1]:.2f} | p09(para): pos={pa[-2]:.2f} neg={na[-2]:.2f}")

    # Also check top 5 opposite-pole latents (neg > pos)
    mask_rev = neg_active_cnt >= 4
    masked_rev = torch.where(mask_rev, -gap, torch.tensor(-1e9))
    r_vals, r_idx = torch.topk(masked_rev, 5)
    print("\nTop 5 opposite-pole latents (neg > pos):")
    for idx, val in zip(r_idx.tolist(), r_vals.tolist()):
        if val < -1e8:
            continue
        pa = pos_acts[:, idx].tolist()
        na = neg_acts[:, idx].tolist()
        wins = sum(1 for a, b in zip(pa, na) if b > a)
        print(f"  Latent {idx:5d}: neg-pos={val:+.3f} | neg_mean={mean_neg[idx]:.3f} ({neg_active_cnt[idx].item()}/10) | "
              f"pos_mean={mean_pos[idx]:.3f} ({pos_active_cnt[idx].item()}/10) | wins={wins}/10 | "
              f"p10(conf): pos={pa[-1]:.2f} neg={na[-1]:.2f}")


def main():
    model, sae = load_model_and_sae()
    evaluate_dev_suite(model, sae, "OPT4_PAST_VS_PRESENT", DEV_PAST_PRESENT, " was", " is")
    evaluate_dev_suite(model, sae, "OPT1_NEGATION_NO_YES", DEV_NEGATION_YESNO, " no", " yes")
    evaluate_dev_suite(model, sae, "OPT1_NEGATION_FALSE_TRUE", DEV_NEGATION_FALSETRUE, " false", " true")
    evaluate_dev_suite(model, sae, "OPT3_OBLIGATION_MUST_MAY", DEV_OBLIGATION_PERM, " must", " may")
    evaluate_dev_suite(model, sae, "OPT2_UNCERTAINTY_MIGHT_WILL", DEV_UNCERTAINTY, " might", " will")


if __name__ == "__main__":
    main()
