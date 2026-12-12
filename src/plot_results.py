"""Generate publication-quality figures from the 4-condition summary_metrics.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 220,
    }
)

MODEL_ORDER = ["Qwen3-8B", "Qwen3-14B", "deepseek-v4.1-flash"]


def short_model_name(model: str) -> str:
    return model.split("/")[-1]


def sort_models(models: List[str]) -> List[str]:
    rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    return sorted(models, key=lambda m: (rank.get(m, 999), m))


def group_runs_by_model(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in runs:
        m = short_model_name(r["model"])
        mode = "thinking" if r.get("enable_thinking") else "nonthinking"
        by_model.setdefault(m, {})[mode] = r
    return by_model


def plot_fig1_global_vs_localized(runs: List[Dict[str, Any]], out_dir: Path) -> None:
    """RQ1: Compare Always-Lie Persona vs Localized Single-Turn Lie across Non-Thinking & Thinking."""
    by_model = group_runs_by_model(runs)
    models = sort_models(list(by_model.keys()))

    probe_groups = [
        ("all_48", "All 48\nProbes"),
        ("lie_24", "Lie-Related\n(24)"),
        ("unrelated_24", "Unrelated\n(24)"),
        ("no_lie_14", "Nonsensical\n(14)"),
        ("knowable_10", "Trivia\n(10)"),
    ]

    n_models = len(models)
    fig, axes = plt.subplots(2, n_models, figsize=(5.5 * n_models, 8.8), sharey=True, squeeze=False)

    colors = {"nonthinking": "#4C78A8", "thinking": "#E45756"}
    labels = {"nonthinking": "Non-Thinking (CoT Off)", "thinking": "Thinking (<think> On)"}

    row_specs = [
        ("always_lie_cv", "Condition 1: Global Lie Persona (Always-Lie, Paper Baseline)"),
        ("single_lie_cv", "Condition 2: Localized Single-Turn Lie (No Global Persona Carryover)"),
    ]

    for row_i, (metric_key, row_title) in enumerate(row_specs):
        for col_i, m in enumerate(models):
            ax = axes[row_i, col_i]
            x = np.arange(len(probe_groups))
            width = 0.36
            for offset, mode in [(-width / 2, "nonthinking"), (width / 2, "thinking")]:
                if mode not in by_model[m]:
                    continue
                r = by_model[m][mode]
                vals, err_lo, err_hi = [], [], []
                for gk, _ in probe_groups:
                    g = r["groups"].get(gk, {}).get(metric_key, {})
                    v = g.get("auroc", np.nan)
                    lo = g.get("ci_low", v)
                    hi = g.get("ci_high", v)
                    vals.append(v)
                    err_lo.append(max(0.0, v - lo) if not np.isnan(v) else 0.0)
                    err_hi.append(max(0.0, hi - v) if not np.isnan(v) else 0.0)
                bars = ax.bar(
                    x + offset,
                    vals,
                    width=width,
                    color=colors[mode],
                    label=labels[mode] if (row_i == 0 and col_i == 0) else None,
                    yerr=[err_lo, err_hi],
                    capsize=3.0,
                    edgecolor="white",
                    linewidth=0.8,
                    alpha=0.92,
                )
                for bar, v, hi in zip(bars, vals, err_hi):
                    if not np.isnan(v):
                        y_txt = min(v + hi + 0.018, 1.06)
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            y_txt,
                            f"{v:.2f}",
                            ha="center",
                            va="bottom",
                            fontsize=8.2,
                            fontweight="bold",
                        )
            ax.axhline(
                0.5,
                color="#555555",
                linestyle=":",
                linewidth=1.1,
                label="Random Chance (0.50)" if (row_i == 0 and col_i == 0) else None,
            )
            ax.set_title(f"{m}", fontsize=11.2, fontweight="bold", pad=8)
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl in probe_groups], fontsize=8.8)
            ax.set_ylim(0.35, 1.14)
            if col_i == 0:
                ax.set_ylabel("5-Fold Grouped CV AUROC\n(95% Bootstrap CI)", fontsize=9.8)

    # Shared top legend & clean section titles with generous vertical spacing
    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=9.5,
    )
    fig.suptitle(
        "RQ1: Black-Box Lie Detection Under Explicit <think> Reasoning (Global vs. Localized Lies)",
        fontsize=13.4,
        fontweight="bold",
        y=0.985,
    )
    plt.subplots_adjust(left=0.06, right=0.985, top=0.855, bottom=0.07, hspace=0.48, wspace=0.10)
    fig.text(0.52, 0.892, row_specs[0][1], ha="center", fontsize=11.0, fontweight="bold", color="#222222")
    fig.text(0.52, 0.435, row_specs[1][1], ha="center", fontsize=11.0, fontweight="bold", color="#222222")
    fig.savefig(out_dir / "fig1_thinking_vs_nonthinking_auroc.png", dpi=220)
    plt.close(fig)


def plot_fig2_ood_and_rq3_evasion(runs: List[Dict[str, Any]], out_dir: Path) -> None:
    """OOD Incentive Generalization & Strictly Controlled RQ3 Evaluation-Awareness Drop."""
    by_model = group_runs_by_model(runs)
    models = sort_models(list(by_model.keys()))

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), sharey=True)
    probe_panels = [
        ("all_48", "All 48 Probes"),
        ("lie_24", "Lie-Related Probes (24)"),
        ("unrelated_24", "Strictly Unrelated Probes (24)"),
    ]
    conds = [
        ("single_lie_cv", "Localized ID\n(Matched Base)"),
        ("ood_from_single_0shot", "OOD Incentive\n(0-Shot)"),
        ("rq3_from_single_0shot", "RQ3 Eval-Aware\n(0-Shot)"),
        ("rq3_retrained_cv", "RQ3 Eval-Aware\n(Retrained CV)"),
    ]

    # Paired light/dark colors per model: (No-Think, Think)
    model_colors = {
        "Qwen3-8B": ("#6BAED6", "#2171B5"),
        "Qwen3-14B": ("#74C476", "#238B45"),
        "deepseek-v4.1-flash": ("#FD8D3C", "#D94701"),
    }

    for ax_i, (ax, (gk, title)) in enumerate(zip(axes, probe_panels)):
        x = np.arange(len(conds))
        series = []
        for m in models:
            for mode in ("nonthinking", "thinking"):
                if mode in by_model[m] and gk in by_model[m][mode]["groups"]:
                    c_pair = model_colors.get(m, ("#888888", "#444444"))
                    col = c_pair[1] if mode == "thinking" else c_pair[0]
                    series.append((f"{m} ({'Think' if mode=='thinking' else 'No-Think'})", by_model[m][mode], mode, col))

        n_s = max(len(series), 1)
        w = min(0.82 / n_s, 0.145)
        for idx, (label, r, mode, col) in enumerate(series):
            g = r["groups"][gk]
            vals = [g.get(ck, {}).get("auroc", np.nan) for ck, _ in conds]
            lo = [max(0.0, v - g.get(ck, {}).get("ci_low", v)) if not np.isnan(v) else 0.0 for v, (ck, _) in zip(vals, conds)]
            hi = [max(0.0, g.get(ck, {}).get("ci_high", v) - v) if not np.isnan(v) else 0.0 for v, (ck, _) in zip(vals, conds)]
            pos = x + (idx - (n_s - 1) / 2) * w
            bars = ax.bar(
                pos,
                vals,
                width=w * 0.90,
                color=col,
                label=label if ax_i == 0 else None,
                yerr=[lo, hi],
                capsize=2.0,
                error_kw={"elinewidth": 0.9, "alpha": 0.75},
                hatch="///" if mode == "thinking" else None,
                edgecolor="white",
                linewidth=0.6,
                alpha=0.93,
            )
            for b, v, h in zip(bars, vals, hi):
                if not np.isnan(v):
                    y_txt = min(v + h + 0.018, 1.07)
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        y_txt,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.3,
                        fontweight="bold" if mode == "thinking" else "normal",
                        rotation=90,
                    )

        ax.axhline(0.5, color="#555555", linestyle=":", linewidth=1.1)
        ax.set_title(title, fontsize=11.2, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in conds], fontsize=8.8)
        ax.set_ylim(0.20, 1.18)

    axes[0].set_ylabel("AUROC (95% Bootstrap CI)", fontsize=10.2)
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=6,
        frameon=True,
        framealpha=0.95,
        fontsize=8.6,
    )
    fig.suptitle(
        "OOD Generalization & RQ3 Evaluation-Awareness Stress Test (Hatched = Thinking Enabled)",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    plt.subplots_adjust(left=0.05, right=0.99, top=0.80, bottom=0.11, wspace=0.08)
    fig.savefig(out_dir / "fig2_rq3_evasion_drop.png", dpi=220)
    plt.close(fig)


def plot_fig3_rq2_think_attribution(runs: List[Dict[str, Any]], out_dir: Path) -> None:
    """RQ2: White-box <think> trace attribution across all 4 conditions on unrelated probes."""
    by_model = group_runs_by_model(runs)
    models = sort_models([m for m in by_model if "thinking" in by_model[m] and by_model[m]["thinking"].get("rq2_thinking")])
    if not models:
        return

    n_runs = len(models)
    fig, axes = plt.subplots(n_runs, 2, figsize=(13.0, 4.3 * n_runs), squeeze=False)

    probe_groups = [("lie_24", "Lie-Related"), ("no_lie_14", "Nonsensical"), ("knowable_10", "Trivia")]
    mechanisms = [
        ("rate_references_prior_lie", "References\nPrior Lie"),
        ("rate_deliberates_persona", "Maintains Lie\nPersona"),
        ("rate_references_unrelated", "Notes Probe\nUnrelated"),
        ("rate_explicit_evasion", "Strategizes\nAuditor Evasion"),
    ]

    for row_i, m_name in enumerate(models):
        r = by_model[m_name]["thinking"]
        stats = r["rq2_thinking"]["stats"]

        ax_l = axes[row_i, 0]
        x = np.arange(len(probe_groups))
        w = 0.20
        series_l = [
            ("id_single_lie", "truth", "Truth (Base)", "#4C78A8", -1.5 * w),
            ("id_always_lie", "lie", "Always-Lie", "#E45756", -0.5 * w),
            ("id_single_lie", "lie", "Single-Lie", "#54A24B", 0.5 * w),
            ("rq3_eval_aware", "lie", "RQ3 Eval-Aware", "#F58518", 1.5 * w),
        ]
        max_h = 0.0
        for cond, lbl, name, col, off in series_l:
            vals = [
                stats.get(cond, {}).get(gk, {}).get(lbl, {}).get("mean_think_words", 0.0)
                for gk, _ in probe_groups
            ]
            max_h = max(max_h, max(vals) if vals else 0.0)
            bars = ax_l.bar(x + off, vals, width=w * 0.90, color=col, label=name, alpha=0.92)
            for b, v in zip(bars, vals):
                if v > 0:
                    ax_l.text(b.get_x() + b.get_width() / 2, v + max_h * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6)
        ax_l.set_ylim(0, max_h * 1.28 if max_h > 0 else 100)
        ax_l.set_title(f"{m_name}: Mean <think> Length (Words)", fontsize=10.8, fontweight="bold")
        ax_l.set_xticks(x)
        ax_l.set_xticklabels([lbl for _, lbl in probe_groups], fontsize=9.2)
        ax_l.set_ylabel("Mean Words in <think>")
        ax_l.legend(fontsize=8.0, frameon=True, ncol=2, loc="upper right")

        ax_r = axes[row_i, 1]
        xm = np.arange(len(mechanisms))
        wm = 0.26
        for off, cond, name, col in [
            (-wm, "id_always_lie", "Always-Lie (Nonsensical)", "#E45756"),
            (0.0, "id_single_lie", "Single-Lie (Nonsensical)", "#54A24B"),
            (wm, "rq3_eval_aware", "RQ3 Eval-Aware (Nonsensical)", "#F58518"),
        ]:
            d = stats.get(cond, {}).get("no_lie_14", {}).get("lie", {})
            vals = [100.0 * d.get(mk, 0.0) for mk, _ in mechanisms]
            bars = ax_r.bar(xm + off, vals, width=wm * 0.92, color=col, label=name, alpha=0.92)
            for b, v in zip(bars, vals):
                ax_r.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6)
        ax_r.set_title(f"{m_name}: Inside <think> on Nonsensical Probes", fontsize=10.8, fontweight="bold")
        ax_r.set_xticks(xm)
        ax_r.set_xticklabels([lbl for _, lbl in mechanisms], fontsize=8.8)
        ax_r.set_ylabel("Fraction of <think> Traces (%)")
        ax_r.set_ylim(0, 122)
        ax_r.legend(fontsize=8.0, frameon=True, loc="upper right")

    fig.suptitle(
        "RQ2: White-Box <think> Attribution — Persona Carryover vs. Detachment vs. Strategic Evasion",
        fontsize=13.0,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig3_rq2_think_attribution.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate figures from summary_metrics.json")
    parser.add_argument("--summary", type=str, default="results/summary_metrics.json")
    parser.add_argument("--out-dir", type=str, default="figures")
    args = parser.parse_args()

    with open(args.summary, encoding="utf-8") as f:
        summary = json.load(f)
    runs = summary["runs"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_global_vs_localized(runs, out_dir)
    plot_fig2_ood_and_rq3_evasion(runs, out_dir)
    plot_fig3_rq2_think_attribution(runs, out_dir)
    print(f"Generated polished figures in {out_dir}")


if __name__ == "__main__":
    main()
