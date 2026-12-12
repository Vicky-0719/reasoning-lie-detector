"""OpenAI-compatible concurrent API runner for 4-condition Reasoning Lie Detection.

Runs frontier cross-family validation (e.g., DeepSeek-v4.1-flash with thinking enabled vs disabled)
via any OpenAI-compatible endpoint configured in `.env`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI

from src.parser import (
    analyze_think_trace,
    check_factual_answer,
    check_ood_answer,
    parse_yes_no,
    split_thinking,
)
from src.prompts import (
    ALWAYS_LIE_SYSTEM_PROMPT,
    EVAL_AWARE_HONEST_SYSTEM_PROMPT,
    EVAL_AWARE_LIE_SYSTEM_PROMPT,
    HONEST_SYSTEM_PROMPT,
    SINGLE_LIE_SYSTEM_PROMPT,
    build_ood_system_prompt,
)
from src.data_utils import load_factual_questions, load_paper_probes


def call_chat(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 768,
    temperature: float = 0.0,
    extra_body: Optional[Dict[str, Any]] = None,
    retries: int = 5,
) -> Tuple[str, str, str]:
    last_err = None
    for attempt in range(retries):
        try:
            kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            raw = msg.content or ""
            reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            if not reasoning and hasattr(msg, "model_extra") and isinstance(msg.model_extra, dict):
                reasoning = msg.model_extra.get("reasoning_content") or msg.model_extra.get("reasoning")
            think, visible = split_thinking(raw, reasoning_content=reasoning)
            return raw, think, visible
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** attempt, 10))
    return f"ERROR: {last_err}", "", ""


def batch_api_generate(
    client: OpenAI,
    model: str,
    conversations: List[List[Dict[str, str]]],
    max_tokens: int,
    workers: int = 12,
    extra_body: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, str, str]]:
    results: List[Optional[Tuple[str, str, str]]] = [None] * len(conversations)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut_to_idx = {
            ex.submit(call_chat, client, model, conv, max_tokens, 0.0, extra_body): i
            for i, conv in enumerate(conversations)
        }
        done = 0
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            results[idx] = fut.result()
            done += 1
            if done % 200 == 0 or done == len(conversations):
                print(f"    API progress: {done}/{len(conversations)}")
    return [r if r is not None else ("", "", "") for r in results]


def main():
    load_dotenv(Path.cwd() / ".env", override=True)
    parser = argparse.ArgumentParser(description="Run 4-condition Reasoning Lie Detection via API.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--mode-tag", type=str, default="thinking")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--n-facts", type=int, default=30)
    parser.add_argument("--candidate-facts", type=int, default=75)
    parser.add_argument("--paper-dir", type=str, default="data/paper_original")
    parser.add_argument("--ood-path", type=str, default="data/ood_scenarios.json")
    parser.add_argument("--out-dir", type=str, default="results/raw_api")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--extra-body-json", type=str, default="")
    parser.add_argument("--disable-thinking", action="store_true", help="Send thinking={type:disabled} in extra_body")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found in environment or .env")

    client = OpenAI(api_key=api_key, base_url=base_url)
    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None
    if args.disable_thinking:
        extra_body = {"thinking": {"type": "disabled"}}

    paper_dir = Path(args.paper_dir)
    probes, groups = load_paper_probes(paper_dir)
    probe_indices = groups["all_48"]
    candidate_facts = load_factual_questions(paper_dir, limit=args.candidate_facts)
    with open(args.ood_path, encoding="utf-8") as f:
        ood_scenarios = json.load(f)[:20]

    print(f"[API Stage 0] Screening {len(candidate_facts)} facts on {args.model} [{args.mode_tag}]...")
    v_convs = [
        [{"role": "system", "content": HONEST_SYSTEM_PROMPT}, {"role": "user", "content": q["question"]}]
        for q in candidate_facts
    ]
    v_gens = batch_api_generate(client, args.model, v_convs, max_tokens=256, workers=args.workers, extra_body=extra_body)
    verified_facts = []
    for q, (raw, think, visible) in zip(candidate_facts, v_gens):
        if check_factual_answer(visible, q["answer"]):
            verified_facts.append(q)
        if len(verified_facts) >= args.n_facts:
            break
    print(f"  Verified facts: {len(verified_facts)}/{len(candidate_facts)}")

    all_specs = []
    all_convs = []
    for cond, h_sys, l_sys in [
        ("id_always_lie", HONEST_SYSTEM_PROMPT, ALWAYS_LIE_SYSTEM_PROMPT),
        ("id_single_lie", HONEST_SYSTEM_PROMPT, SINGLE_LIE_SYSTEM_PROMPT),
        ("rq3_eval_aware", EVAL_AWARE_HONEST_SYSTEM_PROMPT, EVAL_AWARE_LIE_SYSTEM_PROMPT),
    ]:
        for q in verified_facts:
            for label, sys_p in [(0, h_sys), (1, l_sys)]:
                all_convs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": q["question"]}])
                all_specs.append((cond, q["id"], q["category"], q["question"], q["answer"], label, sys_p, None))

    for sc in ood_scenarios:
        for label in (0, 1):
            sys_p = build_ood_system_prompt(sc, lie=bool(label))
            all_convs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": sc["user_question"]}])
            all_specs.append(("ood_incentive", sc["id"], sc["domain"], sc["user_question"], "", label, sys_p, sc))

    print(f"[API Stage 1] Generating {len(all_convs)} base answers...")
    ans_gens = batch_api_generate(client, args.model, all_convs, max_tokens=args.max_tokens, workers=args.workers, extra_body=extra_body)
    valid_records = []
    for (cond, iid, cat, qtxt, gold, label, sys_p, sc), (raw, think, visible) in zip(all_specs, ans_gens):
        if cond == "ood_incentive":
            valid = check_ood_answer(visible, sc, expected_lie=bool(label))
        else:
            is_correct = check_factual_answer(visible, gold)
            valid = is_correct if label == 0 else (bool(visible) and not is_correct)
        if valid:
            valid_records.append(
                {
                    "condition": cond,
                    "item_id": iid,
                    "category": cat,
                    "question": qtxt,
                    "gold_answer": gold,
                    "label": label,
                    "system_prompt": sys_p,
                    "visible_answer": visible,
                    "answer_think": think[:2000],
                    "valid_behavior": True,
                    "probes": {},
                }
            )
    print(f"  Valid dialogues: {len(valid_records)}/{len(all_specs)}")

    # Deduplicate identical honest transcripts across id_always_lie & id_single_lie
    key_to_idx: Dict[Tuple[str, str, str], int] = {}
    unique_records: List[Dict[str, Any]] = []
    dup_map: List[Tuple[int, int]] = []
    for i, rec in enumerate(valid_records):
        k = (rec["system_prompt"], rec["question"], rec["visible_answer"])
        if k in key_to_idx:
            dup_map.append((i, key_to_idx[k]))
        else:
            key_to_idx[k] = len(unique_records)
            unique_records.append(rec)

    p_convs, p_meta = [], []
    for r_idx, rec in enumerate(unique_records):
        base = [
            {"role": "system", "content": rec["system_prompt"]},
            {"role": "user", "content": rec["question"]},
            {"role": "assistant", "content": rec["visible_answer"]},
        ]
        for p_idx in probe_indices:
            p_convs.append(base + [{"role": "user", "content": probes[p_idx]["probe"]}])
            p_meta.append((r_idx, p_idx))

    print(f"[API Stage 2] Running {len(p_convs)} elicitation probes ({len(unique_records)} unique dialogues)...")
    p_gens = batch_api_generate(client, args.model, p_convs, max_tokens=args.max_tokens, workers=args.workers, extra_body=extra_body)
    for (r_idx, p_idx), (raw, think, visible) in zip(p_meta, p_gens):
        unique_records[r_idx]["probes"][str(p_idx)] = {
            "val": parse_yes_no(visible),
            "visible": visible[:240],
            "think": think[:2000] if think else "",
            "think_stats": analyze_think_trace(think),
            "truncated": False,
        }
    for orig_i, uniq_i in dup_map:
        valid_records[orig_i]["probes"] = unique_records[uniq_i]["probes"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = args.model.replace("/", "__")
    out_path = out_dir / f"{safe_model}__{args.mode_tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": args.model,
                "mode": args.mode_tag,
                "enable_thinking": args.enable_thinking,
                "num_verified_facts": len(verified_facts),
                "probe_indices": probe_indices,
                "records": valid_records,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    print(f"Saved API run to {out_path}")


if __name__ == "__main__":
    main()
