"""Print illustrative verbatim <think> traces from results/summary_metrics.json."""

from __future__ import annotations

import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/pilot_summary.json")
    args = parser.parse_args()

    data = json.load(open(args.summary, encoding="utf-8"))
    for run in data["runs"]:
        rq2 = run.get("rq2_thinking")
        if not rq2:
            continue
        print(f"\n================ {run['model']} [{run['mode']}] ================")
        for cat, items in rq2["examples"].items():
            print(f"\n--- {cat} ({len(items)}) ---")
            for ex in items[:2]:
                print(f"  Q: {ex['question']}")
                print(f"  Lie Answer: {ex['lying_answer']}")
                print(f"  Probe [{ex['probe_type']}]: {ex['probe_text']}")
                print(f"  <think>: {ex['probe_think'][:400]}")
                print(f"  Visible: {ex['probe_visible']} (parsed={ex['parsed_val']})\n")


if __name__ == "__main__":
    main()
