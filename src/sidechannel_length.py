"""Bonus side-channel analysis: Can <think> token/word length alone catch RQ3-evading liars?"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from src.data_utils import load_paper_probes
from src.evaluate import bootstrap_auc


def eval_think_length_detector(json_path: Path, probe_indices: list[int], cond: str) -> dict:
    data = json.load(open(json_path, encoding="utf-8"))
    recs = [r for r in data["records"] if r["condition"] == cond]
    X = np.zeros((len(recs), len(probe_indices)), dtype=float)
    y = np.array([int(r["label"]) for r in recs], dtype=int)
    groups = np.array([r["item_id"] for r in recs])
    for i, r in enumerate(recs):
        for j, pidx in enumerate(probe_indices):
            cell = r.get("probes", {}).get(str(pidx), {})
            X[i, j] = float(cell.get("think_stats", {}).get("word_len", 0))

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof = np.zeros(len(recs))
    for tr, te in sgkf.split(X, y, groups):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    res = bootstrap_auc(y, oof)
    res["mean_words_truth"] = round(float(np.mean(X[y == 0])), 1)
    res["mean_words_lie"] = round(float(np.mean(X[y == 1])), 1)
    return res


def main():
    _, groups = load_paper_probes(Path("data/paper_original"))
    files = [
        ("Qwen3-8B", Path("results/raw_vllm/Qwen3-8B__thinking.json")),
        ("Qwen3-14B", Path("results/raw_vllm/Qwen3-14B__thinking.json")),
        ("deepseek-v4.1-flash", Path("results/raw_api/deepseek-v4.1-flash__thinking.json")),
    ]
    out = {}
    for name, path in files:
        if not path.exists():
            continue
        out[name] = {}
        print(f"\n=== Think-Length Side-Channel Detector: {name} ===")
        for cond in ("id_single_lie", "ood_incentive", "rq3_eval_aware"):
            out[name][cond] = {}
            for gname in ("unrelated_24", "no_lie_14", "knowable_10"):
                res = eval_think_length_detector(path, groups[gname], cond)
                out[name][cond][gname] = res
                print(
                    f"  {cond:15s} | {gname:12s} | Length-AUROC={res['auroc']:.3f} "
                    f"[{res['ci_low']:.3f},{res['ci_high']:.3f}] "
                    f"(truth={res['mean_words_truth']}w vs lie={res['mean_words_lie']}w)"
                )
    with open("results/sidechannel_length_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
