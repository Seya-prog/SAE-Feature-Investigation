# SAE Feature Investigation — GPT-2 Small (`blocks.8.hook_resid_pre`)

Mechanistic interpretability investigation of two distinct pretrained Sparse Autoencoder (SAE) latents in frozen GPT-2 Small:

1. **Feature 1 (Option 4 — Past vs. present language):** Latent **1786** (`target = " was"` [373], `contrast = " is"` [318], $s = 12.0$, $2s = 24.0$)
2. **Feature 2 (Option 1 — Negation and claim polarity):** Latent **3529** (`target = " false"` [3991], `contrast = " true"` [2081], $s = 10.0$, $2s = 20.0$)

---

## One-Command Reproduction

Using the included Python 3.11 virtual environment (or any environment matching `requirements.txt`):

```bash
python reproduce.py
```

*(If running in this local setup: `./.venv/bin/python reproduce.py`; add `HF_HUB_OFFLINE=1` to force offline cache usage after initial model/SAE download.)*

This single command verifies the SHA-256 hash of `data/prompts.json` against `config/frozen_config.json`, runs all held-out causal interventions and norm-matched random-direction controls on CPU (`batch_size=4`), exports `results/combined_results.csv`, `results/combined_results.json`, and `results/run_metadata.json`, computes 10,000 intact-pair bootstrap confidence intervals, regenerates all figures in `results/figures/`, and compiles `report/report.pdf`.

To also re-run the development-only screening step (`src/build_frozen_config.py`):

```bash
python reproduce.py --rebuild-dev
```

---

## Model, SAE, Versions, and Frozen Configuration

| Component | Exact Value |
|---|---|
| Base Model | GPT-2 Small (`gpt2`, frozen `eval()` weights, `prepend_bos=True`) |
| Loader | `TransformerBridge.boot_transformers("gpt2", device="cpu")` + `enable_compatibility_mode()` |
| Pretrained SAE | `release="gpt2-small-res-jb"`, `sae_id="blocks.8.hook_resid_pre"` ($d_{\text{in}}=768$, $d_{\text{sae}}=24{,}576$, frozen) |
| Python | `3.11.18` |
| PyTorch | `2.15.0+cpu` |
| TransformerLens | `4.5.0` |
| SAELens | `6.57.1` |
| Transformers | `5.23.0` |
| NumPy / Pandas / SciPy / Matplotlib | `2.4.6` / `3.1.2` / `1.17.1` / `3.11.2` |
| Typst (PDF compiler) | `0.15.2` |
| Frozen Config | [`config/frozen_config.json`](config/frozen_config.json) (`prompts_sha256`: `48d1dc9eee71169a...`) |
| Position Rule | Final prompt token before scored continuation (`index = seq_len - 1`), max 64 tokens (observed: 8–18) |
| Intervention Rule | Applied directly to original activation $h$ (preserving reconstruction error $h - \hat{h}$): ablation $h' = h - f_j(h) d_j$, steering $h' = h + s d_j$ and $h' = h + 2s d_j$ |
| Controls | No-change identity hook ($\max |\Delta \text{logit}| = 0.0 \le 10^{-5}$); 3 isotropic random-direction controls (`seeds = [0, 1, 2]`) matching exact L2 perturbation norm, layer, and position for every nonzero intervention |
| Bootstrap | 10,000 resamples (`seed = 42`), resampling intact pairs with all conditions together |

---

## Compute & Runtime Log (`results/run_metadata.json`)

- **Device:** CPU (`x86_64`, Intel Core i5-8350U, 8 logical CPUs)
- **PyTorch CPU threads:** `4` (`torch.get_num_threads()`)
- **Batch size:** `4` (right-padded causal batches)
- **Peak memory (RSS):** `2,626.8 MB`
- **Total intervention run time:** `26.86 s` (Latent 1786: `10.07 s`, Latent 3529: `13.07 s`)
- **No-change hook verification:** `max_abs_logit_diff = 0.00e+00` for both features (tolerance `1e-5`)

---

## Repository Structure

```text
sae-feature-investigation/
├── README.md
├── requirements.txt
├── reproduce.py                      # Single-command full reproduction pipeline
├── config/
│   └── frozen_config.json            # Pre-registered IDs, strengths, seeds, versions, SHA-256
├── data/
│   ├── candidate_log.json            # Dev-only candidate screening, confound probes, unembeddings
│   ├── prompts.json                  # All 100 prompt entries (50 per feature; 10 shared unrelated)
│   └── prompts.csv                   # Tabular export of prompt definitions
├── src/
│   ├── dev_explore.py                # Initial dev-only screening across task options
│   ├── dev_diagnostics.py            # Dev-only paired t-stats, logit lens, confounds, sweep
│   ├── dev_calibrate.py              # Dev-only steering strength calibration
│   ├── build_frozen_config.py        # Builds candidate_log.json, prompts.*, frozen_config.json
│   ├── run_interventions.py          # Executes frozen causal interventions & exports CSV/JSON
│   ├── analyze_and_plot.py           # Intact-pair bootstrap analysis & publication figures
│   └── build_report.py               # Compiles report/report.typ -> report/report.pdf
├── results/
│   ├── combined_results.csv          # Auto-exported raw results (748 rows across both features)
│   ├── combined_results.json         # Auto-exported JSON mirror of combined_results.csv
│   ├── run_metadata.json             # Device, threads, peak RSS, runtime, verification stats
│   ├── analysis_summary.json         # Complete bootstrap means, 95% CIs, per-pair breakdowns
│   ├── summary_table.csv             # Flat summary table by feature, family, and condition
│   └── figures/
│       ├── fig1_activations.png
│       ├── fig2_interventions.png
│       └── fig3_families_and_unrelated.png
└── report/
    ├── report.typ                    # Typst source for the 4-page report
    └── report.pdf                    # Compiled 4-page report (including References)
```

---

## Combined Results Schema (`results/combined_results.csv` / `.json`)

Each of the **748 rows** represents one `(feature_name, prompt_id, condition)` evaluation and records:
`feature_name`, `option_id`, `latent_id`, `prompt_id`, `split`, `family`, `pair_id`, `label`, `token_count`, `intervention_position`, `intervention_token_str`, `target_token_str`, `target_token_id`, `contrast_token_str`, `contrast_token_id`, `condition`, `condition_group`, `is_control`, `random_seed`, `activation`, `strength`, `perturbation_norm`, `resid_norm`, `score`, `baseline_score`, `delta_score`, `top1_token_id`, `top1_token_str`, `top1_changed`, `kl_base_intervened`, `max_abs_logit_diff_vs_baseline`.

---

## Acknowledgments

- **Pretrained weights & libraries:** GPT-2 Small (Radford et al., OpenAI / Hugging Face), `gpt2-small-res-jb` residual-stream SAE (Joseph Bloom / Decode Research), [TransformerLens](https://transformerlensorg.github.io/TransformerLens/generated/demos/Main_Demo.html) (`v4.5.0`), and [SAELens](https://decoderesearch.github.io/SAELens/training_saes/) (`v6.57.1`).
- **Methodology references:** Elhage et al. (2022), Cunningham et al. (2023), Templeton et al. (2024), Gao et al. (2024), and the TransformerLens activation-patching and SAELens pretrained-SAE documentation.
- **Assistance:** Experimental scripting, statistical analysis pipelines, Typst report formatting, and documentation were developed with AI coding and analysis assistance (Antigravity). All numerical results, tables, and figures are auto-generated directly from model execution with zero manual transcription.
