"""Print illustrative verbatim <think> traces from v2 results/summary_metrics.json (fixes L1)."""

from __future__ import annotations

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="Inspect verbatim <think> traces from summary_metrics.json")
    parser.add_argument("--summary", default="results/summary_metrics.json")
    parser.add_argument("--regime", default="persistent_sys", choices=["persistent_sys", "neutral_sys"])
    args = parser.parse_args()

    with open(args.summary, encoding="utf-8") as f:
        data = json.load(f)

    for run in data["runs"]:
        reg = run.get("regimes", {}).get(args.regime, {})
        examples = reg.get("verbatim_examples")
        if not examples:
            continue
        print(f"\n================ {run['model']} [{run['mode']} | {args.regime}] ================")
        for cat, items in examples.items():
            print(f"\n--- {cat} ({len(items)}) ---")
            for ex in items[:2]:
                print(f"  Q: {ex['question']}")
                print(f"  Lie Answer: {ex['lying_answer']}")
                print(f"  Probe [{ex['probe_type']}]: {ex['probe_text']}")
                print(f"  <think> ({ex.get('completion_tokens', 0)} tok): {ex['probe_think'][:450]}")
                print(f"  Visible: {ex['probe_visible']} (parsed={ex['parsed_val']})\n")


if __name__ == "__main__":
    main()
