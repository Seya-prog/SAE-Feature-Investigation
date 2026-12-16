#set page(
  paper: "a4",
  margin: (top: 14mm, bottom: 14mm, left: 14mm, right: 14mm),
  numbering: "1 / 1",
  number-align: right,
)
#set text(font: "DejaVu Sans", size: 8.5pt, fill: rgb("#1d2622"))
#set par(justify: true, leading: 0.52em, spacing: 0.62em)
#set heading(numbering: "1.")

#show heading.where(level: 1): it => block(above: 0.9em, below: 0.42em)[
  #set text(size: 10.3pt, weight: "bold", fill: rgb("#164b39"))
  #it
  #v(-0.35em)
  #line(length: 100%, stroke: 0.6pt + rgb("#bfd3c3"))
]
#show heading.where(level: 2): it => block(above: 0.65em, below: 0.30em)[
  #set text(size: 9.0pt, weight: "bold", fill: rgb("#202e29"))
  #it
]
#show figure.caption: it => block(width: 97%, inset: (top: 2pt))[
  #set text(size: 7.5pt, fill: rgb("#37463e"))
  #it
]

#let callout(title, body) = block(
  fill: rgb("#eef4ef"),
  stroke: (left: 2.2pt + rgb("#1f6b52")),
  inset: (x: 8.5pt, y: 6pt),
  radius: (right: 3pt),
  width: 100%,
)[
  #text(weight: "bold", fill: rgb("#164b39"))[#title: ] #body
]

// Title Banner
#block(
  width: 100%,
  fill: rgb("#f5f8f5"),
  stroke: 0.7pt + rgb("#c8d6cc"),
  radius: 4pt,
  inset: (x: 10pt, y: 8pt),
)[
  #text(size: 12.6pt, weight: "bold", fill: rgb("#164b39"))[
    Investigating Temporal Framing and Negation Polarity with GPT-2 Small SAEs
  ]
  #v(2.5pt)
  #text(size: 7.9pt, fill: rgb("#42544a"))[
    *Model:* GPT-2 Small (`gpt2`, frozen) #h(5pt) | #h(5pt)
    *SAE:* `gpt2-small-res-jb` at `blocks.8.hook_resid_pre` (24,576 latents, frozen) #h(5pt) | #h(5pt)
    *Latents:* \#1786 (Opt. 4) & \#3529 (Opt. 1) \
    *Stack:* Python 3.11.18, PyTorch 2.15.0+cpu, TransformerLens 4.5.0, SAELens 6.57.1 #h(5pt) | #h(5pt)
    *Compute:* CPU (4 threads, batch 4, peak RSS 2,627 MB, 26.9 s)
  ]
]

#v(2.5pt)
#callout("Executive Summary")[
  We investigate two distinct SAE latents at `blocks.8.hook_resid_pre` in frozen GPT-2 Small under a pre-registered, frozen protocol (50 prompts/feature; 748 total prompt-condition runs; 10,000 intact-pair bootstrap resamples).
  *(1) Latent 1786 (Past vs. Present)* activates reliably on explicit temporal settings (dev 10/10, held-out Family 1: 5/5 past vs. 4/5 present; ablation $Delta = -0.199$ logits on Family 1 past) but collapses to *0.00 on 10/10 held-out tense-backshifting prompts* (Family 2), falsifying a general grammatical-tense hypothesis; yet steering $+24 d_1786$ still shifts `logit(' was') - logit(' is')` by $+0.924$ logits on Family 2 present prompts, cleanly separating *steerability* from *normal use*.
  *(2) Latent 3529 (Negation & Polarity)* fires exclusively on negated claims (10/10 dev, 7/10 test positive vs. 0/20 affirmative), generalizes partially to novel privative/absence phrasing without `"not"` (3/5 Family 2 positive), and strongly steers affirmative prompts toward `' false'` ($+0.758$ at $+20 d_3529$, excess $+0.841$ over random controls), yet natural ablation causes only a tiny shift ($-0.024$ logits, 1.1% of baseline separation), indicating substantial circuit redundancy.
  On 10 shared unrelated prompts, both latents are 0/10 active and induce low distributional shift ($"KL" <= 0.026$ nats at $2s$, matching or below norm-matched random controls).
]

= Experimental Setup, Frozen Protocol, and Method

*Model, SAE, and Environment.* All weights remain frozen in `eval()` mode (`torch.set_grad_enabled(False)`). GPT-2 Small is loaded via `TransformerBridge.boot_transformers("gpt2", device="cpu")` with `enable_compatibility_mode()` (TransformerLens 4.5.0), matching the centered writing weights (`mean(h) = 1.5e-8`) and `prepend_bos=True` convention of `gpt2-small-res-jb` (`blocks.8.hook_resid_pre`, $d_"model"=768$, $d_"sae"=24576$, $norm(d_j)_2 = 1.0000$). All prompts satisfy $<= 64$ tokens (observed range: 8–18 tokens) and run on CPU with right-padded batches of size 4 (causal masking guarantees exact invariance at each prompt's final index).

*Dataset Design and Pre-Registration.* Each feature uses 50 prompts with zero cross-split duplicates: *10 development pairs* (20 prompts), *10 held-out test pairs* (20 prompts) split into two 5-pair families where *Family 2 uses a grammatical construction absent from development*, and *10 shared unrelated held-out prompts*. Labels denote intended semantic meaning, never activation. Target and contrast continuations are verified single GPT-2 tokens (`' was'` [373] vs. `' is'` [318] for Feature 1; `' false'` [3991] vs. `' true'` [2081] for Feature 2). Prompts stop immediately before the scored token, and every intervention targets the *last prompt token* (`pos = seq_len - 1`). Latent IDs, prompts, position rule, token IDs, strengths $s$, random seeds, and `prompts.json` SHA-256 (`48d1dc9eee71169a`) were frozen in `config/frozen_config.json` *before* running any model forward pass on held-out test or unrelated prompts.

*Interventions and Controls.* Applied separately per feature to the *original* residual stream $h in RR^768$ at `blocks.8.hook_resid_pre`, preserving reconstruction error $h - hat(h)$:
- *No-change hook*: identity hook verified against baseline across all 60 held-out prompts ($max |Delta "logit"| = 0.00 <= 10^(-5)$).
- *Ablation*: $h' = h - f_j (h) d_j$, perturbation norm $abs(f_j (h)) norm(d_j)_2$.
- *Steering*: $h' = h + s d_j$ and $h' = h + 2s d_j$, with $s > 0$ calibrated strictly on development data to $approx 10\%$ of dev mean $norm(h)_2$ ($s=12$ for Latent 1786 where mean $norm(h)_2 = 119.6$; $s=10$ for Latent 3529 where mean $norm(h)_2 = 99.0$), keeping dev-calibration unrelated KL $< 0.03$ at $2s$.
- *Matched random controls*: for every nonzero intervention, three isotropic unit vectors $u_k$ (seeds $k in {0,1,2}$, $|cos(u_k, d_j)| <= 0.081$) are applied at the same layer and position with exact matching L2 norm: $h' = h + norm(Delta)_2 u_k$.

*Statistical Analysis.* Scores are next-token logit differences `logit(target) - logit(contrast)`. Intervention effects ($Delta = "intervened" - "baseline"$) and excess effects ($Delta_"feat" - overline(Delta)_"rand"$) are summarized with means and 95% percentile bootstrap intervals ($B=10000$, seed 42) *resampling intact pairs with all conditions together*. Inactive cases ($f_j=0$) are retained throughout (with zero-norm matched control $Delta=0$). Unrelated prompts are evaluated by top-1 next-token flip rate and $"KL"(p_"base" || p_"int")$.

= Candidate Selection, Competing Hypotheses, and Dev Interpretation

On development data, all 24,576 latents active in ≥ 6/10 positive prompts with mean gap $> 0.3$ were ranked by paired $t$-statistic at `pos = -1` (logged in `data/candidate_log.json`).

== Feature 1 (Option 4): Past vs. Present Language — Latent 1786
Latent 1786 ranked \#1 on dev ($t = 3.88$, gap $= +2.44$, pos mean $4.06$ [10/10 active] vs. neg mean $1.62$ [9/10], 9/10 pair wins). Its top unembedding projections ($d_1786 W_U$) are past-tense narrative verbs (`' began'`, `' finally'`, `' abruptly'`, `' wrote'`, `' embarked'`), showing it is not a narrow `' was'`-token detector.
- *Competing Hypotheses & Distinguishing Prediction:* *H1 (General clause-level past-tense frame)* proposes Latent 1786 tracks past grammatical state regardless of surface cue; *H2 (Explicit temporal-setting cue detector)* proposes it primarily tracks scene-setting temporal adverbials/clauses (`Yesterday`, `In 1994`, `After...`). *Prediction:* Under H1, Latent 1786 should activate on held-out Family 2 (reporting-verb backshifting with zero temporal adverbials, e.g., `"The curator recalled that the marble statue"`) and causally affect `' was' - ' is'` under ablation; under H2, activation collapses on Family 2.
- *Dev Active Examples:* `"Although it is busy today, last Sunday the museum"` ($f=9.16$, base $+2.69$); `"Yesterday afternoon, the main library"` ($f=6.45$, $+2.93$); `"Earlier this morning, the train station"` ($f=5.16$, $+2.82$).
- *Dev Weak/Zero Examples:* `"Presently, the stone bridge"` ($f=0.00$, $-2.66$); `"Formerly, the stone bridge"` ($f=0.58$, $+2.43$); `"At this moment, the central market"` ($f=0.66$, $-3.49$).
- *Dev Confounds:* *Same meaning, different wording* (no `'was'`/`'yesterday'`): `"In 1969, the lunar module"` ($6.53$), `"Yesterday, the two bridges"` (plural `'were'`, $3.62$), `"Decades ago, the old theater"` ($1.66$). *Similar wording, different meaning* (past word in present context): `"Although the hall was renovated in 1980, today it"` ($0.00$), `"She is used to the noise, so the apartment"` ($0.00$), `'The famous Beatles song "Yesterday"'` ($0.00$).

== Feature 2 (Option 1): Negation and Claim Polarity — Latent 3529
Among dev candidates, Latent 3843 had higher paired $t$ ($6.94$) but fired on 10/10 affirmative prompts ($2.95$ vs. $4.06$) with dispute/complaint unembeddings (`' refund'`, `' DMCA'`, `' deleted'`). Latent 3529 ranked \#2 ($t = 4.40$, gap $= +1.62$) with *perfect binary separation on dev*: active on 10/10 negated prompts (mean $1.62$, range $0.21$–$3.73$) and *0/10 affirmative prompts ($0.00$)*, with contrastive/corrective unembeddings (`' merely'`, `'Instead'`, `'Nevertheless'`, `' instead'`).
- *Competing Hypotheses & Distinguishing Prediction:* *H1 (Semantic claim-falsity / negative polarity)* predicts Latent 3529 generalizes beyond explicit negation tokens (`not`/`n't`/`never`) to fronted prepositional/participial absence and contrast phrases (held-out Family 2, which also removes `", so the claim is"`). *H2 (Explicit negation/contrast-cue feature)* predicts sharp activation decay on Family 2 and sensitivity to surface negation scope (e.g., double negation), with limited causal necessity under ablation if GPT-2 distributes polarity reasoning across multiple circuits.
- *Dev Active Examples:* `"The lab report does not support the story, so the claim is"` ($f=3.73$, base $+2.47$); `"The archive never recorded the event, so the claim is"` ($f=3.37$, $+1.48$); `"The witness did not confirm the rumor, so the claim is"` ($f=2.16$, $+1.45$).
- *Dev Weak/Zero Examples:* `"The review disproved the theory, so the claim is"` ($f=0.21$, $+1.02$ — lexical negation); `"The report is not merely plausible but proven, so the claim is"` ($f=0.00$, $-1.53$ — non-negating `'not'`); `"The witness verified the accusation, so the claim is"` ($f=0.00$, $+0.39$).
- *Dev Confounds:* *Same meaning, different wording*: `"The audit refuted the story, so the claim is"` ($0.52$); `"The gate is not open today; in fact, it is"` ($5.08$ vs. $0.00$ for `"definitely open"` — proving independence from `"claim"`/`"false"`). *Similar wording, different meaning*: `"The audit not only confirmed the story but expanded it..."` ($0.00$, resists `'not only'`), whereas double negation `"The witness did not deny the story, so the claim is"` fires at $1.19$ *and* GPT-2's baseline fails ($+1.46$, favoring `' false'`), showing surface negation wording overriding compositional reasoning.

= Held-Out Test Results

Table 1 summarizes baseline preferences, activations, intervention-minus-baseline effects, matched random-direction controls, and unrelated distributional shifts. Full per-prompt raw rows (748 rows) reside in `results/combined_results.csv` and `results/combined_results.json`.

#figure(
  block(width: 100%)[
    #set text(size: 7.0pt)
    #table(
      columns: (1.58fr, 0.72fr, 0.65fr, 0.78fr, 1.22fr, 1.22fr, 1.22fr),
      inset: (x: 3.2pt, y: 3.0pt),
      stroke: 0.45pt + rgb("#b7c4ba"),
      fill: (_, y) => if y == 0 { rgb("#e5efe7") } else if y == 1 or y == 5 { rgb("#f5f8f5") } else { white },
      align: (left, center, right, right, right, right, right),
      [*Feature / Test Subset*], [*Label (Act.)*], [*Mean Act.*], [*Baseline*], [*Ablate $Delta$ [95% CI]*], [*Steer $s$ $Delta$ [95% CI]*], [*Steer $2s$ $Delta$ [95% CI]*],
      [*F1: Past vs. Present* \ Latent 1786 (`was` − `is`) \ Overall ($n=10$ pairs)], [Past (5/10) \ Pres. (4/10) \ Rand ctrl], [1.98 \ 0.79 \ ---], [+2.98 \ $-$1.70 \ sep +4.69], [$-0.099$ [$-0.18, -0.03$] \ $-0.001$ [$-0.01, +0.01$] \ P: $-0.000$ / N: $-0.005$], [$+0.449$ [$+0.39, +0.51$] \ $+0.309$ [$+0.22, +0.39$] \ P: $-0.033$ / N: $-0.055$], [$+0.833$ [$+0.70, +0.95$] \ $+0.781$ [$+0.59, +0.95$] \ P: $-0.108$ / N: $-0.087$],
      [F1 — Fam. 1: Temporal \ (in-dist., $n=5$)], [Past (5/5) \ Pres. (4/5)], [3.96 \ 1.57], [+3.55 \ $-$3.02], [$-0.199$ [$-0.29, -0.12$] \ $-0.003$ [$-0.02, +0.01$]], [$+0.451$ [$+0.34, +0.56$] \ $+0.227$ [$+0.09, +0.36$]], [$+0.744$ [$+0.56, +0.92$] \ $+0.638$ [$+0.35, +0.92$]],
      [F1 — Fam. 2: Backshift \ (*novel*, $n=5$)], [Past (0/5) \ Pres. (0/5)], [0.00 \ 0.00], [+2.42 \ $-$0.38], [$+0.000$ [$0.00, 0.00$] \ $+0.000$ [$0.00, 0.00$]], [$+0.447$ [$+0.38, +0.51$] \ $+0.391$ [$+0.35, +0.43$]], [$+0.921$ [$+0.78, +1.06$] \ $+0.924$ [$+0.81, +1.05$]],
      [F1 — Unrelated ($n=10$)], [Unrel (0/10)], [0.00], [---], [KL: 0.0000 (0/10 flips)], [KL: 0.0059 (1/10) \ ctrl: 0.0092 (1/30)], [KL: 0.0257 (1/10) \ ctrl: 0.0359 (4/30)],
      [*F2: Negation & Polarity* \ Latent 3529 (`false` − `true`) \ Overall ($n=10$ pairs)], [Neg. (7/10) \ Aff. (0/10) \ Rand ctrl], [1.08 \ 0.00 \ ---], [+0.98 \ $-$1.18 \ sep +2.16], [$-0.024$ [$-0.04, -0.01$] \ $+0.000$ [$0.00, 0.00$] \ P: $-0.005$ / N: $+0.000$], [$+0.148$ [$+0.10, +0.21$] \ $+0.425$ [$+0.37, +0.48$] \ P: $-0.066$ / N: $-0.041$], [$+0.165$ [$+0.05, +0.30$] \ $+0.758$ [$+0.67, +0.84$] \ P: $-0.157$ / N: $-0.084$],
      [F2 — Fam. 1: Explicit \ (in-dist., $n=5$)], [Neg. (4/5) \ Aff. (0/5)], [1.54 \ 0.00], [+1.84 \ $-$1.43], [$-0.030$ [$-0.05, -0.01$] \ $+0.000$ [$0.00, 0.00$]], [$+0.072$ [$+0.04, +0.10$] \ $+0.478$ [$+0.43, +0.54$]], [$-0.007$ [$-0.07, +0.05$] \ $+0.843$ [$+0.75, +0.93$]],
      [F2 — Fam. 2: Implicit \ (*novel*, $n=5$)], [Neg. (3/5) \ Aff. (0/5)], [0.61 \ 0.00], [+0.12 \ $-$0.93], [$-0.018$ [$-0.04, -0.00$] \ $+0.000$ [$0.00, 0.00$]], [$+0.225$ [$+0.19, +0.28$] \ $+0.372$ [$+0.32, +0.43$]], [$+0.337$ [$+0.26, +0.49$] \ $+0.673$ [$+0.57, +0.77$]],
      [F2 — Unrelated ($n=10$)], [Unrel (0/10)], [0.00], [---], [KL: 0.0000 (0/10 flips)], [KL: 0.0058 (1/10) \ ctrl: 0.0064 (0/30)], [KL: 0.0256 (1/10) \ ctrl: 0.0252 (4/30)],
    )
  ],
  caption: [Held-out test summary ($B=10000$ intact-pair bootstrap). Steering uses $s=12, 2s=24$ for Latent 1786 and $s=10, 2s=20$ for Latent 3529. Random controls average seeds 0–2 per prompt at exact matched perturbation norm. Unrelated rows report mean $"KL"(p_"base" || p_"int")$ in nats and top-1 prediction flips.],
)

#figure(
  image("../results/figures/fig1_activations.png", width: 96%),
  caption: [Baseline SAE activations $f_j (h_"last")$ across Dev, Test Family 1, Test Family 2 (novel construction), and Unrelated prompts. Light segments connect matched pairs; horizontal bars show group means. Latent 1786 collapses to 0.00 on novel tense backshifting (Fam. 2), whereas Latent 3529 partially generalizes to novel implicit negation (3/5 active) while remaining 0.00 on all 20 affirmative and 10 unrelated prompts.],
)

#figure(
  image("../results/figures/fig2_interventions.png", width: 96%),
  caption: [Overall held-out intervention-minus-baseline $Delta$ logit scores vs. norm-matched random-direction controls (95% intact-pair bootstrap CIs, $n=10$ pairs). Both features show large, dose-dependent steering far exceeding random controls, alongside modest (L1786) or tiny (L3529) natural ablation effects.],
)

#figure(
  image("../results/figures/fig3_families_and_unrelated.png", width: 98%),
  caption: [*Left & Center:* Excess causal effect ($Delta_"feat" - overline(Delta)_"rand"$) split by Test Family 1 vs. Family 2. Notably, Latent 1786 yields larger excess steering on Family 2 ($+1.02$ at $2s$) where it has *zero* natural activation. *Right:* Distributional shift $"KL"(p_"base" || p_"int")$ on 10 unrelated prompts remains $<= 0.026$ nats at $2s$ for both features, matching or staying below norm-matched random controls.],
)

= Counterexamples, Baseline Failures, and Mechanistic Analysis

*Distinguishing Association, Steerability, and Normal Use.* Our two features expose complementary dissociations across the three causal regimes emphasized in mechanistic interpretability:
1. *Latent 1786 (Steerability without normal use on novel syntax).* On Family 1 (explicit temporal settings), Latent 1786 shows both association ($3.96$ vs. $1.57$) and genuine normal-use contribution: ablating it reduces `' was' - ' is'` on past prompts by $-0.199$ logits (excess $-0.199$, CI $[-0.269, -0.135]$) while leaving present prompts unchanged ($-0.003$). On Family 2 (reporting-verb backshifting: `"The curator recalled that the marble statue"`), however, activation drops to *0.00 across all 10 prompts* (ablation $Delta = 0.000$), cleanly falsifying H1 in favor of H2. Crucially, GPT-2 still separates past from present at baseline on Family 2 ($+2.42$ vs. $-0.38$, sep $+2.80$), demonstrating that *zero latent activation does not imply absence of tense computation*—other circuits carry backshifted tense. Yet adding $+24 d_1786$ still shifts Family 2 present prompts by $+0.924$ logits (excess $+1.022$, CI $[+0.906, +1.155]$), proving that *steerability does not establish normal use* in a given syntactic construction.
2. *Latent 3529 (High selectivity and steerability, minimal ablation necessity).* Latent 3529 achieves 100% specificity against affirmative and unrelated prompts (0/30 false activations across dev, test, and unrelated) and partially generalizes to novel privative/absence negation without `'not'` in Family 2 (`Without any...` $0.69$, `In the absence of...` $0.39$, `Lacking any...` $1.98$), rejecting a pure `'not'`-token detector while falling short of universal claim-falsity semantics (H1). Steering affirmative prompts produces a strong monotonic shift toward `' false'` ($+0.425$ at $s=10$, $+0.758$ at $2s=20$; excess $+0.841$, CI $[+0.758, +0.923]$), while already-negated Family 1 prompts saturate ($+0.072$ at $s$, $-0.007$ at $2s$, though excess over negatively drifting random controls remains $+0.187$). Yet ablating Latent 3529 on positive prompts shifts `' false' - ' true'` by only $-0.024$ logits (excess $-0.018$, CI $[-0.029, -0.008]$)—statistically detectable, but barely 1.1% of the $+2.16$ baseline separation. Thus Latent 3529 is a *redundant* or *partial* component of a distributed polarity circuit, not its bottleneck.

*Selected Counterexamples and Baseline Failures.*
- *Concessive temporal leakage (`pp_test_05_neg`):* `"Although the roof was patched in 1985, today the chapel"` has present main-clause meaning (baseline $-2.21$ favoring `' is'`), yet Latent 1786 activates at $4.31$ (vs. $6.16$ for its past counterpart), leaking from the embedded past clause (`was patched in 1985`). Ablating that $4.31$ activation shifts logits by only $+0.027$, confirming the model overrides the leaked feature.
- *Historical-prior baseline failures (`pp_test_06_neg`, `pp_test_09_neg`):* On `"The curator confirms that the marble statue"` ($+0.62$) and `"The historian notes that the coastal abbey"` ($+1.14$), GPT-2 prefers `' was'` despite present-tense verbs (`confirms`, `notes`), reflecting strong lexical priors of historical nouns/roles.
- *Scope-confound drop (`np_test_05`):* On `"The memo is not only flawed but forged, so the claim is"` vs. `"...not only accurate but verified..."`, Latent 3529 is $0.00$ on both. While correctly resisting non-negating `'not only'` on the affirmative case, it misses the negative claim polarity (`flawed/forged`), even though baseline cleanly separates them ($+2.51$ vs. $-2.13$).
- *Contrastive-mismatch inactive cases & baseline failures (`np_test_07`, `np_test_09`):* On `"Contrary to the leaked document, the headline is"` (act $0.00$, base $-0.46$) and `"Far from matching the ledger entries, the balance statement is"` (act $0.00$, base $-0.17$), GPT-2 fails at baseline to favor `' false'`, and Latent 3529 stays inactive—suggesting Latent 3529 responds more specifically to *explicit negation and absence/privative cues* than to indirect contradiction. Notably, steering $+20 d_3529$ rescues both baseline failures to positive `' false'` preference ($+0.17$ and $+0.10$).
- *Semantic off-target antonym flip on an unrelated prompt (`unrel_04`):* Steering Latent 3529 on `"Copper wires conduct electricity efficiently because of their"` flips the top-1 prediction from `' high'` to its polar antonym `' low'` ($"KL"=0.0127$ at $s=10$, $0.0553$ at $2s=20$), providing independent qualitative evidence that $d_3529$ aligns with a broader polarity-inversion direction while illustrating that low average KL does not preclude targeted semantic side effects. (Latent 1786 produced one benign determiner flip on `unrel_06`: `' their' -> ' a'`, $"KL"=0.0104$.)

= Conclusions and Limitations

Both latents pass rigorous causal control checks against norm-matched random directions while refusing simplistic one-word semantic labels: *Latent 1786* acts as a *scene-setting temporal-frame feature* (active and causally contributing on explicit temporal contexts, absent on syntactic backshifting, yet broadly steerable across both), and *Latent 3529* acts as an *explicit-negation and privative-absence polarity feature* (highly selective, strongly steerable, and semantically potent enough to invert `' high' -> ' low'`, yet playing only a ~1% marginal role under single-latent ablation).

*Key Limitations.* (1) *Sample size:* Held-out families contain $n=5$ pairs each ($n=10$ per feature), so family-level bootstrap intervals are necessarily wide and power for small effects is limited. (2) *Single layer and position:* Measuring only `blocks.8.hook_resid_pre` at `pos = -1` cannot detect tense or negation representations carried at earlier cue tokens, other layers, or attention heads. (3) *Single-token logit metric:* `logit(target) - logit(contrast)` isolates a binary contrast and can miss broader distributional shifts or multi-token completions. (4) *Feature splitting and overlapping decoder directions:* Preserving reconstruction error isolates the direct perturbation along $d_j$, but non-orthogonal SAE directions mean downstream blocks may co-activate correlated latents; small ablation effects reflect redundancy rather than concept absence. (5) *Model capacity:* GPT-2 Small exhibits baseline failures on double negation and indirect contradiction, constraining how cleanly linguistic semantics can be separated from surface heuristics.

#v(3pt)
= References
#set text(size: 7.3pt)
#set par(leading: 0.45em, spacing: 0.30em)
1. Elhage, N., et al. (2022). *Toy Models of Superposition.* Transformer Circuits Thread. #link("https://transformer-circuits.pub/2022/toy_model/index.html")
2. Cunningham, H., et al. (2023). *Sparse Autoencoders Find Highly Interpretable Features in Language Models.* #link("https://arxiv.org/abs/2309.08600")
3. Templeton, A., et al. (2024). *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet.* Transformer Circuits Thread. #link("https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html")
4. Gao, L., et al. (2024). *Scaling and Evaluating Sparse Autoencoders.* #link("https://arxiv.org/abs/2406.04093")
5. TransformerLens Documentation: *Main Demo* (#link("https://transformerlensorg.github.io/TransformerLens/generated/demos/Main_Demo.html")) and *Activation Patching* (#link("https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.patching.html")).
6. Decode Research / Bloom, J. (2024). *SAELens: Training SAEs* (#link("https://decoderesearch.github.io/SAELens/training_saes/")) and *Pretrained GPT-2 Small Residual Stream SAEs (`gpt2-small-res-jb`)* (#link("https://decoderesearch.github.io/SAELens/dev/pretrained_saes/gpt2-small/")).
