"""Statistical analysis (intact-pair bootstrap CIs) and publication-quality figures.

Reads strictly from results/combined_results.csv, data/candidate_log.json,
config/frozen_config.json, and results/run_metadata.json (zero manual transcription).
Outputs:
- results/analysis_summary.json
- results/summary_table.csv
- results/figures/fig1_activations.png
- results/figures/fig2_interventions.png
- results/figures/fig3_families_and_unrelated.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def bootstrap_ci(arr, boot_idx):
    """Compute mean and 95% percentile bootstrap CI given pre-sampled intact-pair indices."""
    arr = np.asarray(arr, dtype=np.float64)
    samples = arr[boot_idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 4),
        "ci_low": round(float(np.percentile(samples, 2.5)), 4),
        "ci_high": round(float(np.percentile(samples, 97.5)), 4),
        "n": int(len(arr)),
    }


def build_pair_table(df_feat_test_paired):
    """Build one row per intact pair_id with all conditions (pos & neg, feature & matched-control)."""
    pairs = sorted(df_feat_test_paired["pair_id"].unique())
    records = []
    for pid in pairs:
        sub = df_feat_test_paired[df_feat_test_paired["pair_id"] == pid]
        fam = sub["family"].iloc[0]
        rec = {"pair_id": pid, "family": fam}
        for lbl in ["positive", "negative"]:
            s_lbl = sub[sub["label"] == lbl]
            base = s_lbl[s_lbl["condition"] == "baseline"].iloc[0]
            rec[f"{lbl}_prompt_id"] = base["prompt_id"]
            rec[f"{lbl}_activation"] = float(base["activation"])
            rec[f"{lbl}_baseline_score"] = float(base["score"])
            rec[f"{lbl}_noop_diff"] = float(
                s_lbl[s_lbl["condition"] == "no_change"]["max_abs_logit_diff_vs_baseline"].iloc[0]
            )
            for grp in ["ablate", "steer_s", "steer_2s"]:
                feat_row = s_lbl[(s_lbl["condition"] == grp)].iloc[0]
                rec[f"{lbl}_{grp}_delta"] = float(feat_row["delta_score"])
                rec[f"{lbl}_{grp}_norm"] = float(feat_row["perturbation_norm"])
                ctrl_rows = s_lbl[(s_lbl["condition_group"] == grp) & (s_lbl["is_control"] == True)]
                if len(ctrl_rows) > 0:
                    ctrl_delta = float(ctrl_rows["delta_score"].mean())
                    ctrl_norm = float(ctrl_rows["perturbation_norm"].mean())
                else:
                    # Inactive case (perturbation_norm == 0): matched zero-norm control has delta == 0.0
                    ctrl_delta = 0.0
                    ctrl_norm = 0.0
                rec[f"{lbl}_{grp}_ctrl_delta"] = ctrl_delta
                rec[f"{lbl}_{grp}_ctrl_norm"] = ctrl_norm
                rec[f"{lbl}_{grp}_excess"] = float(feat_row["delta_score"]) - ctrl_delta

        rec["act_gap"] = rec["positive_activation"] - rec["negative_activation"]
        rec["baseline_pair_sep"] = rec["positive_baseline_score"] - rec["negative_baseline_score"]
        records.append(rec)
    return pd.DataFrame(records)


def summarize_pair_subset(pair_df, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    m = len(pair_df)
    boot_idx = rng.integers(0, m, size=(n_boot, m))
    out = {
        "n_pairs": int(m),
        "positive_active_count": int((pair_df["positive_activation"] > 0).sum()),
        "negative_active_count": int((pair_df["negative_activation"] > 0).sum()),
        "activation_positive": bootstrap_ci(pair_df["positive_activation"], boot_idx),
        "activation_negative": bootstrap_ci(pair_df["negative_activation"], boot_idx),
        "activation_gap_pos_minus_neg": bootstrap_ci(pair_df["act_gap"], boot_idx),
        "baseline_positive": bootstrap_ci(pair_df["positive_baseline_score"], boot_idx),
        "baseline_negative": bootstrap_ci(pair_df["negative_baseline_score"], boot_idx),
        "baseline_pair_sep": bootstrap_ci(pair_df["baseline_pair_sep"], boot_idx),
        "interventions": {},
    }
    for grp in ["ablate", "steer_s", "steer_2s"]:
        out["interventions"][grp] = {}
        for lbl in ["positive", "negative"]:
            out["interventions"][grp][lbl] = {
                "feature_delta": bootstrap_ci(pair_df[f"{lbl}_{grp}_delta"], boot_idx),
                "control_delta": bootstrap_ci(pair_df[f"{lbl}_{grp}_ctrl_delta"], boot_idx),
                "excess_feature_minus_control": bootstrap_ci(pair_df[f"{lbl}_{grp}_excess"], boot_idx),
                "mean_perturbation_norm": round(float(pair_df[f"{lbl}_{grp}_norm"].mean()), 4),
            }
    return out


def summarize_unrelated(df_unrel, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    base = df_unrel[df_unrel["condition"] == "baseline"].sort_values("prompt_id")
    n = len(base)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    res = {
        "n_prompts": int(n),
        "active_count": int((base["activation"] > 0).sum()),
        "mean_activation": round(float(base["activation"].mean()), 4),
        "max_activation": round(float(base["activation"].max()), 4),
        "conditions": {},
    }
    for grp in ["no_change", "ablate", "steer_s", "steer_2s"]:
        f_sub = df_unrel[(df_unrel["condition"] == grp)].sort_values("prompt_id")
        kl_arr = f_sub["kl_base_intervened"].to_numpy(dtype=np.float64)
        flips = int(f_sub["top1_changed"].sum())
        c_sub = df_unrel[(df_unrel["condition_group"] == grp) & (df_unrel["is_control"] == True)]
        if len(c_sub) > 0:
            # Aggregate per prompt over seeds for intact-prompt bootstrap
            c_per_prompt = (
                c_sub.groupby("prompt_id")[["kl_base_intervened", "top1_changed"]]
                .mean()
                .reindex(base["prompt_id"], fill_value=0.0)
            )
            c_kl = bootstrap_ci(c_per_prompt["kl_base_intervened"].to_numpy(), boot_idx)
            c_flip_rate = round(float(c_sub["top1_changed"].mean()), 4)
            c_flip_str = f"{int(c_sub['top1_changed'].sum())}/{len(c_sub)}"
        else:
            c_kl = {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": n}
            c_flip_rate = 0.0
            c_flip_str = "0/0"
        res["conditions"][grp] = {
            "feature_kl": bootstrap_ci(kl_arr, boot_idx),
            "feature_kl_max": round(float(kl_arr.max()), 6),
            "feature_top1_flips": flips,
            "feature_top1_flip_rate": round(flips / n, 4),
            "control_kl": c_kl,
            "control_top1_flips": c_flip_str,
            "control_top1_flip_rate": c_flip_rate,
        }
    return res


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#8a9a90")
    ax.set_axisbelow(True)


def make_fig1_activations(df, frozen_cfg):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300)
    feat_specs = [
        (
            "past_vs_present",
            "Feature 1: Past vs. Present (Latent 1786)",
            [
                ("Dev (all 10 pairs)", "dev", None),
                ("Test Fam. 1\n(Temporal cues)", "test", "test_in_dist_temporal"),
                ("Test Fam. 2\n(Novel backshift)", "test", "test_novel_backshift"),
                ("Unrelated\n(Held-out)", "test", "unrelated"),
            ],
            ("Past (pos)", "Present (neg)"),
        ),
        (
            "negation_polarity",
            "Feature 2: Negation & Polarity (Latent 3529)",
            [
                ("Dev (all 10 pairs)", "dev", None),
                ("Test Fam. 1\n(Explicit neg.)", "test", "test_in_dist_explicit"),
                ("Test Fam. 2\n(Novel implicit)", "test", "test_novel_implicit"),
                ("Unrelated\n(Held-out)", "test", "unrelated"),
            ],
            ("Negated (pos)", "Affirmative (neg)"),
        ),
    ]

    c_pos = "#1f6b52"
    c_neg = "#9e5c3a"
    c_unr = "#6c757d"

    for ax, (fname, title, groups, (pos_lbl, neg_lbl)) in zip(axes, feat_specs):
        sub_base = df[(df["feature_name"] == fname) & (df["condition"] == "baseline")]
        style_axes(ax)
        xticks = []
        xlabels = []

        for g_idx, (g_label, split, fam) in enumerate(groups):
            x_center = g_idx * 1.45
            xticks.append(x_center)
            xlabels.append(g_label)

            if fam == "unrelated":
                u_vals = sub_base[sub_base["label"] == "unrelated"]["activation"].to_numpy()
                rng = np.random.default_rng(10 + g_idx)
                xj = x_center + rng.uniform(-0.12, 0.12, size=len(u_vals))
                ax.scatter(xj, u_vals, color=c_unr, s=28, alpha=0.85, zorder=4, label="Unrelated" if g_idx == 3 else None)
                ax.hlines(u_vals.mean(), x_center - 0.22, x_center + 0.22, color="#222222", lw=2.2, zorder=5)
                continue

            if fam is None:
                gsub = sub_base[sub_base["split"] == split]
            else:
                gsub = sub_base[(sub_base["split"] == split) & (sub_base["family"] == fam)]

            p_vals, n_vals = [], []
            for pid in sorted(gsub["pair_id"].unique()):
                pr = gsub[gsub["pair_id"] == pid]
                pv = float(pr[pr["label"] == "positive"]["activation"].iloc[0])
                nv = float(pr[pr["label"] == "negative"]["activation"].iloc[0])
                p_vals.append(pv)
                n_vals.append(nv)
                ax.plot([x_center - 0.24, x_center + 0.24], [pv, nv], color="#c2ccc4", lw=1.0, zorder=2)

            p_vals = np.array(p_vals)
            n_vals = np.array(n_vals)
            ax.scatter(np.full(len(p_vals), x_center - 0.24), p_vals, color=c_pos, s=34, alpha=0.9, zorder=4,
                       label=pos_lbl if g_idx == 0 else None)
            ax.scatter(np.full(len(n_vals), x_center + 0.24), n_vals, color=c_neg, s=34, alpha=0.9, marker="s", zorder=4,
                       label=neg_lbl if g_idx == 0 else None)
            ax.hlines(p_vals.mean(), x_center - 0.42, x_center - 0.06, color=c_pos, lw=2.4, zorder=5)
            ax.hlines(n_vals.mean(), x_center + 0.06, x_center + 0.42, color=c_neg, lw=2.4, zorder=5)

        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=8.5)
        ax.set_ylabel("SAE latent activation $f_j(h_{\\mathrm{last}})$", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.legend(frameon=False, fontsize=8.2, loc="upper right")
        ax.set_ylim(bottom=-0.35)

    plt.tight_layout(w_pad=2.2)
    out_path = FIG_DIR / "fig1_activations.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig2_interventions(summary, frozen_cfg):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.15), dpi=300)
    feat_specs = [
        ("past_vs_present", "Feature 1: Past vs. Present (Latent 1786)\nΔ logit(' was' − ' is')", "Past (pos)", "Present (neg)", 12, 24),
        ("negation_polarity", "Feature 2: Negation & Polarity (Latent 3529)\nΔ logit(' false' − ' true')", "Negated (pos)", "Affirmative (neg)", 10, 20),
    ]

    colors = {
        ("positive", "feat"): "#1f6b52",
        ("positive", "ctrl"): "#9ec2b3",
        ("negative", "feat"): "#a8522d",
        ("negative", "ctrl"): "#dfb7a4",
    }

    for ax, (fname, title, pos_lbl, neg_lbl, s_val, two_s_val) in zip(axes, feat_specs):
        style_axes(ax)
        ov = summary["features"][fname]["test_overall"]["interventions"]
        conds = ["ablate", "steer_s", "steer_2s"]
        cond_labels = ["Ablate\n($-f_j d_j$)", f"Steer $s$\n($+{s_val} d_j$)", f"Steer $2s$\n($+{two_s_val} d_j$)"]

        x = np.arange(len(conds))
        w = 0.18
        offsets = [
            ("positive", "feat", -1.5 * w, f"{pos_lbl} — Feature"),
            ("positive", "ctrl", -0.5 * w, f"{pos_lbl} — Rand ctrl"),
            ("negative", "feat", +0.5 * w, f"{neg_lbl} — Feature"),
            ("negative", "ctrl", +1.5 * w, f"{neg_lbl} — Rand ctrl"),
        ]

        for lbl, kind, off, leg in offsets:
            means, yerr_lo, yerr_hi = [], [], []
            for c in conds:
                stat = ov[c][lbl]["feature_delta" if kind == "feat" else "control_delta"]
                m = stat["mean"]
                means.append(m)
                yerr_lo.append(max(0.0, m - stat["ci_low"]))
                yerr_hi.append(max(0.0, stat["ci_high"] - m))
            ax.bar(
                x + off, means, width=w,
                color=colors[(lbl, kind)],
                edgecolor="#2b2b2b" if kind == "feat" else "#666666",
                linewidth=0.7,
                yerr=[yerr_lo, yerr_hi],
                capsize=2.6,
                error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
                label=leg,
                zorder=3,
            )

        ax.axhline(0.0, color="#222222", lw=0.9, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels(cond_labels, fontsize=8.8)
        ax.set_ylabel("Intervention − Baseline Δ score (logits)", fontsize=9.2)
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=8)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 1.24)
        ax.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper left")

    plt.tight_layout(w_pad=2.2)
    out_path = FIG_DIR / "fig2_interventions.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig3_families_and_unrelated(summary):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), dpi=300)

    # Panel A & B: Excess effect (Feature - Matched Random Control) by Test Family (Fam 1 vs Fam 2)
    fam_panels = [
        ("past_vs_present", "Past vs. Present (L1786)\nExcess Δ (Feature − Rand)",
         [("test_in_dist_temporal", "Fam 1: Temporal"), ("test_novel_backshift", "Fam 2: Backshift")]),
        ("negation_polarity", "Negation & Polarity (L3529)\nExcess Δ (Feature − Rand)",
         [("test_in_dist_explicit", "Fam 1: Explicit"), ("test_novel_implicit", "Fam 2: Implicit")]),
    ]
    conds = ["ablate", "steer_s", "steer_2s"]
    clabs = ["Ablate", "Steer $s$", "Steer $2s$"]
    x = np.arange(len(conds))
    w = 0.18

    for ax, (fname, title, fams) in zip(axes[:2], fam_panels):
        style_axes(ax)
        fb = summary["features"][fname]["test_by_family"]
        series = [
            (fams[0][0], "positive", -1.5 * w, f"{fams[0][1]} (pos)", "#1f6b52"),
            (fams[0][0], "negative", -0.5 * w, f"{fams[0][1]} (neg)", "#74b099"),
            (fams[1][0], "positive", +0.5 * w, f"{fams[1][1]} (pos)", "#8f3d1e"),
            (fams[1][0], "negative", +1.5 * w, f"{fams[1][1]} (neg)", "#e09c7d"),
        ]
        for fk, lbl, off, leg, col in series:
            means, lo, hi = [], [], []
            for c in conds:
                st = fb[fk]["interventions"][c][lbl]["excess_feature_minus_control"]
                means.append(st["mean"])
                lo.append(max(0.0, st["mean"] - st["ci_low"]))
                hi.append(max(0.0, st["ci_high"] - st["mean"]))
            ax.bar(x + off, means, width=w, color=col, edgecolor="#333333", lw=0.6,
                   yerr=[lo, hi], capsize=2.2, error_kw={"elinewidth": 0.9}, label=leg, zorder=3)
        ax.axhline(0.0, color="#222222", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(clabs, fontsize=8.5)
        ax.set_ylabel("Excess Δ score (logits)", fontsize=8.8)
        ax.set_title(title, fontsize=9.3, fontweight="bold", pad=7)
        ax.legend(frameon=False, fontsize=7.0, loc="best")

    # Panel C: Unrelated prompts KL(baseline || intervened)
    ax = axes[2]
    style_axes(ax)
    conds_u = ["ablate", "steer_s", "steer_2s"]
    xu = np.arange(len(conds_u))
    wu = 0.18
    u_series = [
        ("past_vs_present", "feature_kl", -1.5 * wu, "L1786 Feature", "#1f6b52"),
        ("past_vs_present", "control_kl", -0.5 * wu, "L1786 Rand ctrl", "#9ec2b3"),
        ("negation_polarity", "feature_kl", +0.5 * wu, "L3529 Feature", "#8f3d1e"),
        ("negation_polarity", "control_kl", +1.5 * wu, "L3529 Rand ctrl", "#dfb7a4"),
    ]
    for fname, key, off, leg, col in u_series:
        u = summary["features"][fname]["unrelated"]["conditions"]
        means, lo, hi = [], [], []
        for c in conds_u:
            st = u[c][key]
            means.append(st["mean"])
            lo.append(max(0.0, st["mean"] - st["ci_low"]))
            hi.append(max(0.0, st["ci_high"] - st["mean"]))
        ax.bar(xu + off, means, width=wu, color=col, edgecolor="#333333", lw=0.6,
               yerr=[lo, hi], capsize=2.2, error_kw={"elinewidth": 0.9}, label=leg, zorder=3)
    ax.set_xticks(xu)
    ax.set_xticklabels(["Ablate", "Steer $s$", "Steer $2s$"], fontsize=8.5)
    ax.set_ylabel("KL(baseline || intervened) [nats]", fontsize=8.8)
    ax.set_title("Unrelated Held-Out Prompts\nDistributional Shift (KL)", fontsize=9.3, fontweight="bold", pad=7)
    ax.legend(frameon=False, fontsize=7.2, loc="upper left")

    plt.tight_layout(w_pad=1.8)
    out_path = FIG_DIR / "fig3_families_and_unrelated.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    frozen_cfg = json.loads((ROOT / "config" / "frozen_config.json").read_text(encoding="utf-8"))
    run_meta = json.loads((RESULTS_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    df = pd.read_csv(RESULTS_DIR / "combined_results.csv")

    n_boot = int(frozen_cfg["protocol"]["bootstrap_resamples"])
    boot_seed = int(frozen_cfg["protocol"]["bootstrap_seed"])

    summary = {
        "run_metadata": run_meta,
        "bootstrap_resamples": n_boot,
        "bootstrap_seed": boot_seed,
        "features": {},
    }
    flat_rows = []

    for feat_name, feat_cfg in frozen_cfg["features"].items():
        df_f = df[df["feature_name"] == feat_name]
        df_dev = df_f[df_f["split"] == "dev"]
        df_test_paired = df_f[(df_f["split"] == "test") & (df_f["label"] != "unrelated")]
        df_unrel = df_f[(df_f["split"] == "test") & (df_f["label"] == "unrelated")]

        pair_df = build_pair_table(df_test_paired)
        overall_stats = summarize_pair_subset(pair_df, n_boot=n_boot, seed=boot_seed)
        fam_stats = {}
        for fam in sorted(pair_df["family"].unique()):
            fam_stats[fam] = summarize_pair_subset(pair_df[pair_df["family"] == fam], n_boot=n_boot, seed=boot_seed)

        unrel_stats = summarize_unrelated(df_unrel, n_boot=n_boot, seed=boot_seed)

        # Per-pair detail table (for counterexample & baseline failure inspection)
        pair_details = pair_df[[
            "pair_id", "family",
            "positive_activation", "negative_activation",
            "positive_baseline_score", "negative_baseline_score",
            "positive_ablate_delta", "positive_ablate_ctrl_delta",
            "negative_ablate_delta", "negative_ablate_ctrl_delta",
            "positive_steer_s_delta", "positive_steer_s_ctrl_delta",
            "negative_steer_s_delta", "negative_steer_s_ctrl_delta",
            "positive_steer_2s_delta", "positive_steer_2s_ctrl_delta",
            "negative_steer_2s_delta", "negative_steer_2s_ctrl_delta",
        ]].round(4).to_dict(orient="records")

        # Dev summary
        dev_pos = df_dev[df_dev["label"] == "positive"]
        dev_neg = df_dev[df_dev["label"] == "negative"]
        dev_summary = {
            "n_pairs": int(len(dev_pos)),
            "pos_act_mean": round(float(dev_pos["activation"].mean()), 4),
            "neg_act_mean": round(float(dev_neg["activation"].mean()), 4),
            "pos_active_count": int((dev_pos["activation"] > 0).sum()),
            "neg_active_count": int((dev_neg["activation"] > 0).sum()),
            "pos_baseline_mean": round(float(dev_pos["score"].mean()), 4),
            "neg_baseline_mean": round(float(dev_neg["score"].mean()), 4),
        }

        summary["features"][feat_name] = {
            "latent_id": feat_cfg["latent_id"],
            "option_id": feat_cfg["option_id"],
            "s": feat_cfg["steering_strength_s"],
            "two_s": feat_cfg["steering_strength_2s"],
            "dev_summary": dev_summary,
            "test_overall": overall_stats,
            "test_by_family": fam_stats,
            "unrelated": unrel_stats,
            "pair_details": pair_details,
        }

        # Populate flat summary table CSV
        for scope_name, stats_obj in [("overall", overall_stats)] + list(fam_stats.items()):
            for grp in ["ablate", "steer_s", "steer_2s"]:
                for lbl in ["positive", "negative"]:
                    entry = stats_obj["interventions"][grp][lbl]
                    flat_rows.append({
                        "feature_name": feat_name,
                        "latent_id": feat_cfg["latent_id"],
                        "scope": scope_name,
                        "condition": grp,
                        "label": lbl,
                        "n_pairs": stats_obj["n_pairs"],
                        "mean_norm": entry["mean_perturbation_norm"],
                        "feat_delta_mean": entry["feature_delta"]["mean"],
                        "feat_delta_ci_lo": entry["feature_delta"]["ci_low"],
                        "feat_delta_ci_hi": entry["feature_delta"]["ci_high"],
                        "ctrl_delta_mean": entry["control_delta"]["mean"],
                        "ctrl_delta_ci_lo": entry["control_delta"]["ci_low"],
                        "ctrl_delta_ci_hi": entry["control_delta"]["ci_high"],
                        "excess_mean": entry["excess_feature_minus_control"]["mean"],
                        "excess_ci_lo": entry["excess_feature_minus_control"]["ci_low"],
                        "excess_ci_hi": entry["excess_feature_minus_control"]["ci_high"],
                    })

    (RESULTS_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(flat_rows).to_csv(RESULTS_DIR / "summary_table.csv", index=False)

    f1 = make_fig1_activations(df, frozen_cfg)
    f2 = make_fig2_interventions(summary, frozen_cfg)
    f3 = make_fig3_families_and_unrelated(summary)
    print(f"Saved analysis_summary.json, summary_table.csv, and figures:\n  {f1}\n  {f2}\n  {f3}")

    # Concise console printout of key held-out test metrics
    for fname, fobj in summary["features"].items():
        ov = fobj["test_overall"]
        un = fobj["unrelated"]
        print(f"\n================ HELD-OUT SUMMARY: {fname} (Latent {fobj['latent_id']}) ================")
        print(f"Activations: pos={ov['activation_positive']['mean']:.3f} [{ov['activation_positive']['ci_low']:.3f}, {ov['activation_positive']['ci_high']:.3f}] ({ov['positive_active_count']}/10 active) | "
              f"neg={ov['activation_negative']['mean']:.3f} [{ov['activation_negative']['ci_low']:.3f}, {ov['activation_negative']['ci_high']:.3f}] ({ov['negative_active_count']}/10 active)")
        print(f"Baseline:    pos={ov['baseline_positive']['mean']:+.3f} [{ov['baseline_positive']['ci_low']:+.3f}, {ov['baseline_positive']['ci_high']:+.3f}] | "
              f"neg={ov['baseline_negative']['mean']:+.3f} [{ov['baseline_negative']['ci_low']:+.3f}, {ov['baseline_negative']['ci_high']:+.3f}] | "
              f"sep={ov['baseline_pair_sep']['mean']:+.3f}")
        for grp in ["ablate", "steer_s", "steer_2s"]:
            for lbl in ["positive", "negative"]:
                st = ov["interventions"][grp][lbl]
                fd = st["feature_delta"]
                cd = st["control_delta"]
                ex = st["excess_feature_minus_control"]
                print(f"  {grp:8s} [{lbl:8s}] | feat={fd['mean']:+.3f} [{fd['ci_low']:+.3f}, {fd['ci_high']:+.3f}] | "
                      f"ctrl={cd['mean']:+.3f} [{cd['ci_low']:+.3f}, {cd['ci_high']:+.3f}] | "
                      f"excess={ex['mean']:+.3f} [{ex['ci_low']:+.3f}, {ex['ci_high']:+.3f}]")
        for fam, fs in fobj["test_by_family"].items():
            print(f"  Family {fam}: act_pos={fs['activation_positive']['mean']:.2f}({fs['positive_active_count']}/5), "
                  f"act_neg={fs['activation_negative']['mean']:.2f}({fs['negative_active_count']}/5), "
                  f"base_pos={fs['baseline_positive']['mean']:+.2f}, base_neg={fs['baseline_negative']['mean']:+.2f}, "
                  f"ablate_pos={fs['interventions']['ablate']['positive']['feature_delta']['mean']:+.3f}, "
                  f"steer2s_neg={fs['interventions']['steer_2s']['negative']['feature_delta']['mean']:+.3f}")
        print(f"  Unrelated (active {un['active_count']}/10, mean act={un['mean_activation']:.3f}):")
        for grp in ["no_change", "ablate", "steer_s", "steer_2s"]:
            uc = un["conditions"][grp]
            print(f"    {grp:9s}: KL={uc['feature_kl']['mean']:.5f} [{uc['feature_kl']['ci_low']:.5f}, {uc['feature_kl']['ci_high']:.5f}], "
                  f"flips={uc['feature_top1_flips']}/10 | ctrl KL={uc['control_kl']['mean']:.5f}, flips={uc['control_top1_flips']}")


if __name__ == "__main__":
    main()
