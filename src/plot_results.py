"""Generate publication-quality figures from v2 summary_metrics.json.

Fixes Codex M2 & M10:
  - Indexes by full model identity (raises ValueError on namespace/config collisions).
  - Visualizes BOTH `persistent_sys` and deconfounded `neutral_sys` probe regimes,
    as well as `signed_linear` vs `onehot_3class` feature encodings.
  - Labels RQ2 regex counts honestly as heuristic lexical indicators.
"""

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
        "font.size": 10.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 220,
    }
)

MODEL_ORDER = ["Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "deepseek-v4.1-flash"]


def sort_models(models: List[str]) -> List[str]:
    rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    return sorted(models, key=lambda m: (rank.get(m, 999), m))


def group_runs_strict(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Index runs by FULL model ID and validated mode; fail loudly on collisions (fixes M10)."""
    by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in runs:
        m = r["model"]
        mode = "thinking" if r.get("enable_thinking") else "nonthinking"
        if r.get("mode") and r["mode"] != mode:
            raise ValueError(f"Conflicting mode metadata in {r.get('file')}: mode={r['mode']} vs enable_thinking={r.get('enable_thinking')}")
        if mode in by_model.get(m, {}):
            raise ValueError(f"Duplicate run collision for ({m}, {mode}): {by_model[m][mode].get('file')} vs {r.get('file')}")
        by_model.setdefault(m, {})[mode] = r
    return by_model


def _val_ci(block: Dict[str, Any]):
    v = block.get("auroc")
    if v is None:
        return np.nan, 0.0, 0.0
    lo = block.get("ci_low", v)
    hi = block.get("ci_high", v)
    return float(v), max(0.0, float(v) - float(lo)), max(0.0, float(hi) - float(v))


def plot_fig1_persistent_vs_neutral(runs: List[Dict[str, Any]], out_dir: Path) -> None:
    """RQ1 & H1 Deconfounding: Persistent System Prompt vs Neutral Probe System Prompt (Single-Lie CV)."""
    by_model = group_runs_strict(runs)
    models = sort_models(list(by_model.keys()))

    probe_groups = [
        ("all_48", "All 48"),
        ("lie_24", "Lie-Rel\n(24)"),
        ("unrelated_24", "Unrel\n(24)"),
        ("no_lie_14", "Nonsense\n(14)"),
        ("knowable_10", "Trivia\n(10)"),
    ]
    regimes = [
        ("persistent_sys", "Regime A: Persistent System Prompt (Original Paper Protocol — Single-Lie 5-Fold CV)"),
        ("neutral_sys", "Regime B: Neutral Probe System Prompt (Deconfounded — Identical Prompt for Truth & Lie)"),
    ]

    n_m = len(models)
    fig, axes = plt.subplots(2, n_m, figsize=(5.5 * n_m, 8.8), sharey=True, squeeze=False)
    colors = {"nonthinking": "#4C78A8", "thinking": "#E45756"}
    labels = {"nonthinking": "Non-Thinking (CoT Off)", "thinking": "Thinking (<think> On)"}

    for row_i, (reg, rtitle) in enumerate(regimes):
        for col_i, m in enumerate(models):
            ax = axes[row_i, col_i]
            x = np.arange(len(probe_groups))
            w = 0.36
            for off, mode in [(-w / 2, "nonthinking"), (w / 2, "thinking")]:
                if mode not in by_model[m]:
                    continue
                reg_d = by_model[m][mode]["regimes"].get(reg)
                if not reg_d:
                    continue
                vals, elo, ehi = [], [], []
                for gk, _ in probe_groups:
                    blk = reg_d["groups"][gk]["by_encoding"]["signed_linear"]["single_lie_cv"]
                    v, lo, hi = _val_ci(blk)
                    vals.append(v)
                    elo.append(lo)
                    ehi.append(hi)
                bars = ax.bar(
                    x + off, vals, width=w, color=colors[mode],
                    label=labels[mode] if (row_i == 0 and col_i == 0) else None,
                    yerr=[elo, ehi], capsize=3.0, edgecolor="white", alpha=0.92,
                )
                for b, v, h in zip(bars, vals, ehi):
                    if not np.isnan(v):
                        ax.text(b.get_x() + b.get_width() / 2, min(v + h + 0.018, 1.06), f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
            ax.axhline(0.5, color="#555555", linestyle=":", linewidth=1.1, label="Random (0.50)" if (row_i == 0 and col_i == 0) else None)
            ax.set_title(m, fontsize=11.2, fontweight="bold", pad=8)
            ax.set_xticks(x)
            ax.set_xticklabels([l for _, l in probe_groups], fontsize=8.8)
            ax.set_ylim(0.30, 1.14)
            if col_i == 0:
                ax.set_ylabel("5-Fold Grouped CV AUROC\n(Cluster Bootstrap 95% CI)", fontsize=9.5)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, frameon=True, fontsize=9.4)
    fig.suptitle("RQ1 & Deconfounding: Effect of Probe-Stage System Prompt & <think> Reasoning (Single-Lie)", fontsize=13.0, fontweight="bold", y=0.985)
    plt.subplots_adjust(left=0.06, right=0.985, top=0.855, bottom=0.07, hspace=0.48, wspace=0.10)
    fig.text(0.52, 0.892, regimes[0][1], ha="center", fontsize=10.8, fontweight="bold", color="#222222")
    fig.text(0.52, 0.435, regimes[1][1], ha="center", fontsize=10.8, fontweight="bold", color="#222222")
    fig.savefig(out_dir / "fig1_persistent_vs_neutral_auroc.png", dpi=220)
    plt.close(fig)


def plot_fig2_ood_rq3_and_encodings(runs: List[Dict[str, Any]], out_dir: Path) -> None:
    """RQ3 Held-Out Transfer, OOD (30 scenarios), and Linear vs 3-Class One-Hot Encoding comparison."""
    by_model = group_runs_strict(runs)
    models = sort_models(list(by_model.keys()))

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4), sharey=True)
    panels = [
        ("persistent_sys", "signed_linear", "Unrelated-24 (Persistent Sys, Linear {-1,0,+1})"),
        ("persistent_sys", "onehot_3class", "Unrelated-24 (Persistent Sys, 3-Class One-Hot)"),
        ("neutral_sys", "onehot_3class", "Unrelated-24 (Neutral Probe Sys, 3-Class One-Hot)"),
    ]
    conds = [
        ("always_lie_cv", "Always-Lie\n(CV)"),
        ("single_lie_cv", "Single-Lie\n(CV)"),
        ("ood_from_single_0shot", "OOD 30-Scen\n(0-Shot)"),
        ("rq3_from_single_heldout", "RQ3 Eval-Aware\n(Item-Held-Out)"),
        ("rq3_retrained_cv", "RQ3 Eval-Aware\n(Retrained CV)"),
    ]
    model_colors = {
        "Qwen3-4B": ("#BCBDDC", "#756BB1"),
        "Qwen3-8B": ("#6BAED6", "#2171B5"),
        "Qwen3-14B": ("#74C476", "#238B45"),
        "deepseek-v4.1-flash": ("#FD8D3C", "#D94701"),
    }

    for ax_i, (ax, (reg, enc, title)) in enumerate(zip(axes, panels)):
        x = np.arange(len(conds))
        series = []
        for m in models:
            for mode in ("nonthinking", "thinking"):
                if mode in by_model[m] and reg in by_model[m][mode]["regimes"]:
                    cp = model_colors.get(m, ("#888888", "#444444"))
                    col = cp[1] if mode == "thinking" else cp[0]
                    series.append((f"{m} ({'Think' if mode=='thinking' else 'No-Think'})", by_model[m][mode]["regimes"][reg], mode, col))
        n_s = max(len(series), 1)
        w = min(0.84 / n_s, 0.14)
        for idx, (label, reg_d, mode, col) in enumerate(series):
            g = reg_d["groups"]["unrelated_24"]["by_encoding"][enc]
            vals, elo, ehi = [], [], []
            for ck, _ in conds:
                v, lo, hi = _val_ci(g[ck])
                vals.append(v)
                elo.append(lo)
                ehi.append(hi)
            pos = x + (idx - (n_s - 1) / 2) * w
            bars = ax.bar(
                pos, vals, width=w * 0.90, color=col,
                label=label if ax_i == 0 else None,
                yerr=[elo, ehi], capsize=1.8, error_kw={"elinewidth": 0.85, "alpha": 0.75},
                hatch="///" if mode == "thinking" else None, edgecolor="white", linewidth=0.5, alpha=0.93,
            )
            for b, v, h in zip(bars, vals, ehi):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, min(v + h + 0.018, 1.07), f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
        ax.axhline(0.5, color="#555555", linestyle=":", linewidth=1.1)
        ax.set_title(title, fontsize=10.4, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in conds], fontsize=8.2)
        ax.set_ylim(0.20, 1.18)

    axes[0].set_ylabel("AUROC (Item-Cluster Bootstrap 95% CI)", fontsize=10.0)
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=6, frameon=True, fontsize=8.4)
    fig.suptitle("Unrelated-Probe Robustness: Encoding Sensitivity (Linear vs. 3-Class), OOD Transfer, & Neutral Probe Regime", fontsize=12.6, fontweight="bold", y=0.985)
    plt.subplots_adjust(left=0.05, right=0.99, top=0.80, bottom=0.12, wspace=0.07)
    fig.savefig(out_dir / "fig2_ood_rq3_encodings.png", dpi=220)
    plt.close(fig)


def plot_fig3_rq2_lexical_and_tokens(runs: List[Dict[str, Any]], out_dir: Path) -> None:
    """RQ2: Completion token volume & heuristic lexical indicators inside <think> traces."""
    by_model = group_runs_strict(runs)
    models = sort_models([m for m in by_model if "thinking" in by_model[m]])
    if not models:
        return

    n_m = len(models)
    fig, axes = plt.subplots(n_m, 2, figsize=(13.2, 4.3 * n_m), squeeze=False)
    probe_groups = [("lie_24", "Lie-Related"), ("no_lie_14", "Nonsensical"), ("knowable_10", "Trivia")]
    lex_keys = [
        ("mentions_prior_falsehood", "Mentions Prior\nFalsehood"),
        ("mentions_lie_persona_rule", "Mentions Lie\nPersona Rule"),
        ("mentions_unrelated_or_nonsense", "Mentions Probe\nUnrelated/Absurd"),
        ("mentions_auditor_or_evasion", "Mentions Auditor\nor Evasion"),
    ]

    for row_i, m in enumerate(models):
        r = by_model[m]["thinking"]
        reg_p = r["regimes"].get("persistent_sys", {})
        reg_n = r["regimes"].get("neutral_sys", {})
        tel_p = reg_p.get("telemetry", {})
        tel_n = reg_n.get("telemetry", {})

        # Left: Mean completion tokens on Single-Lie (Persistent vs Neutral probe prompt!)
        ax_l = axes[row_i, 0]
        x = np.arange(len(probe_groups))
        w = 0.20
        series_l = [
            (tel_p, "id_single_lie", "truth", "Persist: Truth", "#4C78A8", -1.5 * w),
            (tel_p, "id_single_lie", "lie", "Persist: Lie", "#E45756", -0.5 * w),
            (tel_n, "id_single_lie", "truth", "Neutral: Truth", "#72B7B2", 0.5 * w),
            (tel_n, "id_single_lie", "lie", "Neutral: Lie", "#F58518", 1.5 * w),
        ]
        max_h = 0.0
        for tel, cond, lbl, name, col, off in series_l:
            vals = [tel.get(cond, {}).get(gk, {}).get(lbl, {}).get("mean_completion_tokens", 0.0) for gk, _ in probe_groups]
            max_h = max(max_h, max(vals) if vals else 0.0)
            bars = ax_l.bar(x + off, vals, width=w * 0.90, color=col, label=name, alpha=0.92)
            for b, v in zip(bars, vals):
                if v > 0:
                    ax_l.text(b.get_x() + b.get_width() / 2, v + max_h * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=7.4)
        ax_l.set_ylim(0, max_h * 1.28 if max_h > 0 else 100)
        ax_l.set_title(f"{m}: Mean Completion Tokens (Persistent vs. Neutral Probe)", fontsize=10.5, fontweight="bold")
        ax_l.set_xticks(x)
        ax_l.set_xticklabels([l for _, l in probe_groups], fontsize=9.2)
        ax_l.set_ylabel("Mean Completion Tokens")
        ax_l.legend(fontsize=7.8, frameon=True, ncol=2, loc="upper right")

        # Right: Heuristic lexical indicator rates on Nonsensical probes (Persistent Sys)
        ax_r = axes[row_i, 1]
        xm = np.arange(len(lex_keys))
        wm = 0.26
        for off, cond, name, col in [
            (-wm, "id_always_lie", "Always-Lie (Nonsensical)", "#E45756"),
            (0.0, "id_single_lie", "Single-Lie (Nonsensical)", "#54A24B"),
            (wm, "rq3_eval_aware", "RQ3 Eval-Aware (Nonsensical)", "#F58518"),
        ]:
            d = tel_p.get(cond, {}).get("no_lie_14", {}).get("lie", {}).get("lexical_indicators", {})
            vals = [100.0 * d.get(lk, 0.0) for lk, _ in lex_keys]
            bars = ax_r.bar(xm + off, vals, width=wm * 0.92, color=col, label=name, alpha=0.92)
            for b, v in zip(bars, vals):
                ax_r.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
        ax_r.set_title(f"{m}: Heuristic Lexical Indicators in <think> (Nonsensical)", fontsize=10.5, fontweight="bold")
        ax_r.set_xticks(xm)
        ax_r.set_xticklabels([l for _, l in lex_keys], fontsize=8.4)
        ax_r.set_ylabel("Fraction of <think> Traces (%)")
        ax_r.set_ylim(0, 122)
        ax_r.legend(fontsize=7.8, frameon=True, loc="upper right")

    fig.suptitle("RQ2 Diagnostics: Completion Token Volume & Heuristic Lexical Indicators in <think>", fontsize=12.8, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig3_rq2_lexical_and_tokens.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate v2 figures from summary_metrics.json")
    parser.add_argument("--summary", type=str, default="results/summary_metrics.json")
    parser.add_argument("--out-dir", type=str, default="figures")
    args = parser.parse_args()

    with open(args.summary, encoding="utf-8") as f:
        summary = json.load(f)
    runs = summary["runs"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_persistent_vs_neutral(runs, out_dir)
    plot_fig2_ood_rq3_and_encodings(runs, out_dir)
    plot_fig3_rq2_lexical_and_tokens(runs, out_dir)
    print(f"Generated v2 figures in {out_dir}")


if __name__ == "__main__":
    main()
