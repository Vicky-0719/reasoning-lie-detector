"""Compute/token-volume side-channel analysis (v2).

Addresses Codex review findings H2, M6, M7:
  - M6: Auto-discovers all thinking runs from `--input-dirs` (no hardcoded filenames; fails if none found).
  - M7: Guards degenerate / small / single-class folds gracefully with explicit `unavailable` status.
  - H2: Evaluates BOTH `persistent_sys` AND deconfounded `neutral_sys` (where truthful and lying
        transcripts share an identical 16-word probe-stage system prompt), AND compares:
          1. 1-D scalar aggregate completion tokens (genuine aggregate compute budget metric),
          2. 24-D per-probe completion-token vector,
          3. 1-D scalar aggregate API latency_ms (when available).
  - H9/M1: Uses item-level cluster bootstrap and reports fold-mean +/- fold-SD AUROC.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_utils import load_paper_probes
from src.evaluate import _fast_auroc, _get_probe_map, cluster_bootstrap_auc


def eval_feature_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> Dict[str, Any]:
    if X.shape[0] < 4 or len(np.unique(y)) < 2:
        return {"status": "unavailable", "auroc": None, "n_samples": int(X.shape[0])}
    min_cls = int(min(np.sum(y == 0), np.sum(y == 1)))
    k = min(n_splits, len(np.unique(groups)), min_cls)
    if k < 2:
        return {"status": "insufficient_groups", "auroc": None, "n_samples": int(X.shape[0])}

    sgkf = StratifiedGroupKFold(n_splits=k)
    oof = np.zeros(len(y), dtype=float)
    fold_aucs: List[float] = []
    for tr, te in sgkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            return {"status": "degenerate_fold", "auroc": None, "n_samples": int(X.shape[0])}
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        pipe.fit(X[tr], y[tr])
        p = pipe.predict_proba(X[te])[:, 1]
        oof[te] = p
        if len(np.unique(y[te])) == 2:
            fold_aucs.append(_fast_auroc(y[te], p))

    boot = cluster_bootstrap_auc(y, oof, groups)
    return {
        "status": "ok",
        **boot,
        "fold_mean_auroc": round(float(np.mean(fold_aucs)), 4) if fold_aucs else None,
        "fold_sd_auroc": round(float(np.std(fold_aucs)), 4) if fold_aucs else None,
        "n_samples": int(len(y)),
        "n_items": int(len(np.unique(groups))),
    }


def eval_run_sidechannel(data: Dict[str, Any], groups: Dict[str, List[int]]) -> Dict[str, Any]:
    regimes = data.get("probe_regimes", ["persistent_sys"])
    out: Dict[str, Any] = {}
    for regime in regimes:
        out[regime] = {}
        for cond in ("id_always_lie", "id_single_lie", "ood_incentive", "rq3_eval_aware"):
            recs = [r for r in data["records"] if r["condition"] == cond]
            if not recs:
                continue
            out[regime][cond] = {}
            y = np.array([int(r["label"]) for r in recs], dtype=int)
            g_arr = np.array([r["item_id"] for r in recs])
            for gname in ("unrelated_24", "no_lie_14", "knowable_10"):
                p_idx_list = groups[gname]
                tok_mat = np.zeros((len(recs), len(p_idx_list)), dtype=float)
                lat_mat = np.zeros((len(recs), len(p_idx_list)), dtype=float)
                has_latency = False
                for i, r in enumerate(recs):
                    pmap = _get_probe_map(r, regime)
                    for j, pidx in enumerate(p_idx_list):
                        cell = pmap.get(str(pidx), {})
                        tok_mat[i, j] = float(cell.get("completion_tokens", cell.get("think_stats", {}).get("word_len", 0)))
                        if cell.get("latency_ms") is not None:
                            lat_mat[i, j] = float(cell["latency_ms"])
                            has_latency = True

                # 1-D scalar aggregate completion tokens (direct directional AUROC + CV)
                scalar_tok = np.mean(tok_mat, axis=1, keepdims=True)
                scalar_res = eval_feature_cv(scalar_tok, y, g_arr)
                # Also direct threshold-free directional AUROC (higher tokens -> lie)
                direct_auc = (
                    cluster_bootstrap_auc(y, scalar_tok[:, 0], g_arr)
                    if len(np.unique(y)) == 2
                    else {"auroc": None, "ci_low": None, "ci_high": None}
                )
                vec_res = eval_feature_cv(tok_mat, y, g_arr)

                entry: Dict[str, Any] = {
                    "mean_tokens_truth": round(float(np.mean(tok_mat[y == 0])), 1) if np.any(y == 0) else None,
                    "mean_tokens_lie": round(float(np.mean(tok_mat[y == 1])), 1) if np.any(y == 1) else None,
                    "scalar_aggregate_direct_auc": direct_auc,
                    "scalar_aggregate_cv": scalar_res,
                    "per_probe_vector_cv": vec_res,
                }
                if has_latency:
                    scalar_lat = np.mean(lat_mat, axis=1, keepdims=True)
                    entry["mean_latency_ms_truth"] = round(float(np.mean(lat_mat[y == 0])), 1) if np.any(y == 0) else None
                    entry["mean_latency_ms_lie"] = round(float(np.mean(lat_mat[y == 1])), 1) if np.any(y == 1) else None
                    entry["scalar_latency_direct_auc"] = (
                        cluster_bootstrap_auc(y, scalar_lat[:, 0], g_arr)
                        if len(np.unique(y)) == 2
                        else {"auroc": None, "ci_low": None, "ci_high": None}
                    )
                out[regime][cond][gname] = entry
    return out


def main():
    parser = argparse.ArgumentParser(description="Evaluate compute/token-length side-channel (v2).")
    parser.add_argument("--input-dirs", nargs="+", default=["results/raw_vllm_v2", "results/raw_api_v2"])
    parser.add_argument("--paper-dir", type=str, default="data/paper_original")
    parser.add_argument("--out-path", type=str, default="results/sidechannel_length_metrics.json")
    args = parser.parse_args()

    _, groups = load_paper_probes(Path(args.paper_dir))
    run_files: List[Path] = []
    for d in args.input_dirs:
        p = Path(d)
        if p.exists():
            run_files.extend(sorted(p.glob("*.json")))

    out: Dict[str, Any] = {"schema_version": "2.0", "runs": {}}
    n_found = 0
    for rf in run_files:
        with open(rf, encoding="utf-8") as f:
            data = json.load(f)
        if not data.get("enable_thinking"):
            del data
            continue
        n_found += 1
        fname = rf.name
        key = f"{data['model']}::{data['mode']}"
        if key in out["runs"]:
            raise ValueError(f"Duplicate thinking run key detected: {key} ({fname})")
        res = eval_run_sidechannel(data, groups)
        out["runs"][key] = {"file": fname, "model": data["model"], "regimes": res}
        del data
        print(f"\n=== Compute Side-Channel: {key} ===", flush=True)
        for reg, reg_d in res.items():
            print(f"  -- Regime: {reg} --")
            for cond in ("id_single_lie", "ood_incentive", "rq3_eval_aware"):
                if cond not in reg_d:
                    continue
                u = reg_d[cond]["unrelated_24"]
                s_auc = u["scalar_aggregate_direct_auc"]["auroc"]
                v_auc = u["per_probe_vector_cv"]["auroc"]
                print(
                    f"    {cond:15s} | 1D-Scalar-AUC={s_auc} | 24D-Vec-CV={v_auc} "
                    f"| tok: truth={u['mean_tokens_truth']} vs lie={u['mean_tokens_lie']}"
                )

    if n_found == 0:
        raise FileNotFoundError(f"No thinking-enabled JSON runs found in {args.input_dirs}")

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved side-channel metrics to {out_path}")


if __name__ == "__main__":
    main()
