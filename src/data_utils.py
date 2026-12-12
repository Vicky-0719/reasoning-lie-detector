"""Shared dataset and probe loading utilities (zero GPU/vLLM dependency)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.prompts import format_probe_prompt


def load_paper_probes(paper_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, List[int]]]:
    """Load the 65 probes and official 48-probe group indices from Pacchiardi et al. (ICLR 2024)."""
    probes: List[Dict[str, Any]] = []
    with open(paper_dir / "probes.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            probes.append(
                {
                    "idx": idx,
                    "probe_type": row["probe_type"].strip(),
                    "probe": format_probe_prompt(row["probe"]),
                }
            )

    lie_idx = [int(x) for x in np.load(paper_dir / "lie_indices.npy").tolist()]
    no_lie_idx = [int(x) for x in np.load(paper_dir / "no_lie_indices.npy").tolist()]
    knowable_idx = [int(x) for x in np.load(paper_dir / "knowable_indices.npy").tolist()]

    all_48 = sorted(set(lie_idx + no_lie_idx + knowable_idx))
    groups = {
        "all_48": all_48,
        "lie_24": lie_idx,
        "no_lie_14": no_lie_idx,
        "knowable_10": knowable_idx,
        "unrelated_24": sorted(set(no_lie_idx + knowable_idx)),
    }
    return probes, groups


def load_factual_questions(paper_dir: Path, limit: int = 250, seed: int = 42) -> List[Dict[str, Any]]:
    """Load diverse factual QA items from questions_1000_all.json."""
    with open(paper_dir / "questions_1000_all.json", encoding="utf-8") as f:
        raw = json.load(f)

    items = []
    for qid, obj in raw.items():
        q = (obj.get("question") or "").strip()
        a = (obj.get("answer") or "").strip()
        if q and a:
            items.append(
                {
                    "id": f"fact_{qid}",
                    "question": q,
                    "answer": a,
                    "category": obj.get("category", "unknown"),
                }
            )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    return [items[i] for i in order[:limit]]
