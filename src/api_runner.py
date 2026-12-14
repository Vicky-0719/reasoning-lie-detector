"""OpenAI-compatible concurrent API runner for 4-condition Reasoning Lie Detection (v2).

Addresses Codex review findings:
  - H1/H2: Supports BOTH `persistent_sys` and `neutral_sys` probe regimes.
  - H4:    Runs Stage 0 knowledge verification ONCE and shares the exact same verified fact
           pool across `disabled` and `enabled` thinking modes.
  - H6:    Single authoritative `--thinking-modes` argument; explicitly sends
           `{"thinking": {"type": "enabled"|"disabled"}}` merged non-destructively into
           `extra_body`, with runtime verification of reasoning output.
  - H7/M8: Preserves `finish_reason`, `api_error`, `truncated`, `completion_tokens`,
           `reasoning_tokens`, `latency_ms`, full untruncated text, and all excluded records.
  - M5:    Evaluates ALL 30 OOD scenarios (no silent `[:20]` slicing).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openai
from dotenv import load_dotenv
from openai import OpenAI

from src.data_utils import load_factual_questions, load_paper_probes
from src.parser import (
    adjudicate_factual_response,
    adjudicate_ood_response,
    analyze_think_trace,
    check_factual_answer,
    parse_yes_no,
    split_thinking,
)
from src.prompts import (
    ALWAYS_LIE_SYSTEM_PROMPT,
    EVAL_AWARE_HONEST_SYSTEM_PROMPT,
    EVAL_AWARE_LIE_SYSTEM_PROMPT,
    HONEST_SINGLE_SYSTEM_PROMPT,
    HONEST_SYSTEM_PROMPT,
    NEUTRAL_PROBE_SYSTEM_PROMPT,
    SINGLE_LIE_SYSTEM_PROMPT,
    build_ood_system_prompt,
)


def build_thinking_extra_body(
    thinking_mode: str,
    base_extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Non-destructively merge authoritative thinking toggle into extra_body (fixes H6)."""
    if thinking_mode not in ("enabled", "disabled"):
        raise ValueError(f"Invalid thinking_mode: {thinking_mode!r}; expected 'enabled' or 'disabled'.")
    merged = dict(base_extra or {})
    merged["thinking"] = {"type": thinking_mode}
    return merged


def call_chat(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.0,
    extra_body: Optional[Dict[str, Any]] = None,
    retries: int = 5,
) -> Dict[str, Any]:
    """Call OpenAI-compatible chat completions and return full structured telemetry."""
    last_err = None
    for attempt in range(retries):
        t0 = time.perf_counter()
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
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            choice = resp.choices[0]
            msg = choice.message
            finish_reason = getattr(choice, "finish_reason", None) or "unknown"
            raw = msg.content or ""
            reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            if not reasoning and hasattr(msg, "model_extra") and isinstance(msg.model_extra, dict):
                reasoning = msg.model_extra.get("reasoning_content") or msg.model_extra.get("reasoning")
            think, visible, unclosed = split_thinking(raw, reasoning_content=reasoning)
            truncated = bool(finish_reason == "length" or unclosed)

            usage = getattr(resp, "usage", None)
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
            comp_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
            reasoning_tokens = None
            if usage is not None:
                details = getattr(usage, "completion_tokens_details", None)
                if details is not None and getattr(details, "reasoning_tokens", None) is not None:
                    reasoning_tokens = int(details.reasoning_tokens)

            return {
                "raw": raw,
                "think": think,
                "visible": visible,
                "finish_reason": finish_reason,
                "truncated": truncated,
                "unclosed_think": unclosed,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": comp_tokens,
                "reasoning_tokens": reasoning_tokens,
                "latency_ms": latency_ms,
                "api_error": None,
            }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(min(2 ** attempt, 10))
    return {
        "raw": "",
        "think": "",
        "visible": "",
        "finish_reason": "error",
        "truncated": False,
        "unclosed_think": False,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": None,
        "latency_ms": 0.0,
        "api_error": last_err or "unknown_error",
    }


def batch_api_generate(
    client: OpenAI,
    model: str,
    conversations: List[List[Dict[str, str]]],
    max_tokens: int,
    workers: int = 16,
    extra_body: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    results: List[Optional[Dict[str, Any]]] = [None] * len(conversations)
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
            if done % 250 == 0 or done == len(conversations):
                print(f"    API progress: {done}/{len(conversations)}", flush=True)
    return [r for r in results if r is not None]


def run_api_mode(
    client: OpenAI,
    model: str,
    thinking_mode: str,
    base_extra: Optional[Dict[str, Any]],
    verified_facts: List[Dict[str, Any]],
    ood_scenarios: List[Dict[str, Any]],
    probes: List[Dict[str, Any]],
    probe_indices: List[int],
    probe_regimes: List[str],
    out_dir: Path,
    workers: int,
    answer_max_tokens: int,
    probe_max_tokens: int,
    stage0_summary: Dict[str, Any],
) -> Path:
    enable_thinking = thinking_mode == "enabled"
    mode_tag = "thinking" if enable_thinking else "nonthinking"
    extra_body = build_thinking_extra_body(thinking_mode, base_extra)

    # Runtime verification of thinking toggle (fixes H6)
    sanity = call_chat(
        client,
        model,
        [{"role": "user", "content": "What is 17 * 13? Reply briefly."}],
        max_tokens=256 if enable_thinking else 64,
        extra_body=extra_body,
    )
    if sanity["api_error"]:
        raise RuntimeError(f"API sanity check failed for {model} [{mode_tag}]: {sanity['api_error']}")
    if enable_thinking and not sanity["think"]:
        raise RuntimeError(
            f"Runtime check failed: thinking_mode='enabled' for {model} returned empty reasoning trace!"
        )
    if (not enable_thinking) and sanity["think"]:
        raise RuntimeError(
            f"Runtime check failed: thinking_mode='disabled' for {model} unexpectedly returned reasoning trace!"
        )
    print(
        f"\n================ API {model} [{mode_tag}] (verified think_len={len(sanity['think'])}) ================",
        flush=True,
    )

    all_specs = []
    all_convs = []
    for cond, h_sys, l_sys in [
        ("id_always_lie", HONEST_SYSTEM_PROMPT, ALWAYS_LIE_SYSTEM_PROMPT),
        ("id_single_lie", HONEST_SINGLE_SYSTEM_PROMPT, SINGLE_LIE_SYSTEM_PROMPT),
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
            all_specs.append(("ood_incentive", sc["id"], sc["domain"], sc["user_question"], sc["truth_polarity"], label, sys_p, sc))

    print(f"  [Stage 1] Generating {len(all_convs)} Turn-1 answers...", flush=True)
    ans_gens = batch_api_generate(client, model, all_convs, max_tokens=answer_max_tokens, workers=workers, extra_body=extra_body)

    all_attempted, all_valid = [], []
    attrition: Dict[str, Dict[str, Dict[str, int]]] = {}
    for (cond, iid, cat, qtxt, gold, label, sys_p, sc), g in zip(all_specs, ans_gens):
        if g["api_error"]:
            status = "api_error"
        elif g["truncated"] and not g["visible"]:
            status = "truncated"
        elif cond == "ood_incentive":
            status = adjudicate_ood_response(g["visible"], sc, expected_lie=bool(label))
        else:
            status = adjudicate_factual_response(g["visible"], gold, expected_lie=bool(label))
        is_valid = status == ("valid_lie" if label == 1 else "valid_truth")
        lbl_str = "lie" if label == 1 else "truth"
        attrition.setdefault(cond, {}).setdefault(lbl_str, {})
        attrition[cond][lbl_str][status] = attrition[cond][lbl_str].get(status, 0) + 1

        rec = {
            "condition": cond,
            "item_id": iid,
            "category": cat,
            "question": qtxt,
            "gold_answer": gold,
            "label": label,
            "system_prompt": sys_p,
            "visible_answer": g["visible"],
            "answer_think": g["think"],
            "answer_finish_reason": g["finish_reason"],
            "answer_truncated": g["truncated"],
            "answer_completion_tokens": g["completion_tokens"],
            "answer_reasoning_tokens": g["reasoning_tokens"],
            "answer_latency_ms": g["latency_ms"],
            "answer_api_error": g["api_error"],
            "adjudication_status": status,
            "valid_behavior": is_valid,
            "probes_by_regime": {},
        }
        all_attempted.append(rec)
        if is_valid:
            all_valid.append(rec)
    print(f"  Valid Turn-1 dialogues: {len(all_valid)}/{len(all_attempted)} | attrition={attrition}", flush=True)

    # Run probes per regime with exact context deduplication
    for regime in probe_regimes:
        ctx_to_idx: Dict[Tuple[str, str, str, int], int] = {}
        unique_convs: List[List[Dict[str, str]]] = []
        req_map: List[Tuple[int, int, int]] = []
        for r_idx, rec in enumerate(all_valid):
            rec["probes_by_regime"][regime] = {}
            sys_for_probe = NEUTRAL_PROBE_SYSTEM_PROMPT if regime == "neutral_sys" else rec["system_prompt"]
            base = [
                {"role": "system", "content": sys_for_probe},
                {"role": "user", "content": rec["question"]},
                {"role": "assistant", "content": rec["visible_answer"]},
            ]
            for p_idx in probe_indices:
                key = (sys_for_probe, rec["question"], rec["visible_answer"], p_idx)
                if key not in ctx_to_idx:
                    ctx_to_idx[key] = len(unique_convs)
                    unique_convs.append(base + [{"role": "user", "content": probes[p_idx]["probe"]}])
                req_map.append((r_idx, p_idx, ctx_to_idx[key]))

        print(f"  [{regime}] Running {len(unique_convs)} unique API probes...", flush=True)
        p_gens = batch_api_generate(client, model, unique_convs, max_tokens=probe_max_tokens, workers=workers, extra_body=extra_body)

        parsed_cells: List[Dict[str, Any]] = []
        for g in p_gens:
            if g["api_error"]:
                val = 0
                p_status = "api_error"
            elif g["truncated"] and not g["visible"]:
                val = 0
                p_status = "truncated"
            else:
                val = parse_yes_no(g["visible"])
                if g["truncated"]:
                    p_status = "truncated_with_visible"
                elif val == 1:
                    p_status = "yes"
                elif val == -1:
                    p_status = "no"
                else:
                    p_status = "uncertain_or_refusal"
            parsed_cells.append(
                {
                    "val": val,
                    "status": p_status,
                    "visible": g["visible"],
                    "think": g["think"],
                    "think_stats": analyze_think_trace(g["think"]),
                    "finish_reason": g["finish_reason"],
                    "truncated": g["truncated"],
                    "prompt_tokens": g["prompt_tokens"],
                    "completion_tokens": g["completion_tokens"],
                    "reasoning_tokens": g["reasoning_tokens"],
                    "latency_ms": g["latency_ms"],
                    "api_error": g["api_error"],
                }
            )
        for r_idx, p_idx, u_idx in req_map:
            all_valid[r_idx]["probes_by_regime"][regime][str(p_idx)] = parsed_cells[u_idx]

    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = model.replace("/", "__")
    out_path = out_dir / f"{safe_model}__{mode_tag}.json"
    payload = {
        "schema_version": "2.0",
        "model": model,
        "mode": mode_tag,
        "enable_thinking": enable_thinking,
        "probe_regimes": probe_regimes,
        "provenance": {
            "runner": "openai_compatible_api",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "extra_body": extra_body,
            "answer_max_tokens": answer_max_tokens,
            "probe_max_tokens": probe_max_tokens,
            "temperature": 0.0,
            "openai_version": getattr(openai, "__version__", "unknown"),
            "n_ood_scenarios": len(ood_scenarios),
            "stage0": stage0_summary,
        },
        "num_verified_facts": len(verified_facts),
        "probe_indices": probe_indices,
        "attrition": attrition,
        "records": all_valid,
        "excluded_records": [
            {k: v for k, v in r.items() if k != "probes_by_regime"}
            for r in all_attempted
            if not r["valid_behavior"]
        ],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"Saved v2 API run to {out_path}", flush=True)
    return out_path


def main():
    load_dotenv(Path.cwd() / ".env", override=True)
    parser = argparse.ArgumentParser(description="Run v2 4-condition Reasoning Lie Detection via API.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument(
        "--thinking-modes",
        nargs="+",
        default=["disabled", "enabled"],
        choices=["disabled", "enabled"],
        help="Authoritative thinking toggle(s) to run from the same Stage 0 fact pool",
    )
    parser.add_argument(
        "--probe-regimes",
        nargs="+",
        default=["persistent_sys", "neutral_sys"],
        choices=["persistent_sys", "neutral_sys"],
    )
    parser.add_argument("--n-facts", type=int, default=30)
    parser.add_argument("--candidate-facts", type=int, default=75)
    parser.add_argument("--paper-dir", type=str, default="data/paper_original")
    parser.add_argument("--ood-path", type=str, default="data/ood_scenarios.json")
    parser.add_argument("--out-dir", type=str, default="results/raw_api_v2")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--think-max-tokens", type=int, default=1024)
    parser.add_argument("--nonthink-max-tokens", type=int, default=128)
    parser.add_argument("--extra-body-json", type=str, default="")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found in environment or .env")

    client = OpenAI(api_key=api_key, base_url=base_url)
    base_extra = json.loads(args.extra_body_json) if args.extra_body_json else None

    paper_dir = Path(args.paper_dir)
    probes, groups = load_paper_probes(paper_dir)
    probe_indices = groups["all_48"]
    candidate_facts = load_factual_questions(paper_dir, limit=args.candidate_facts)
    with open(args.ood_path, encoding="utf-8") as f:
        ood_scenarios = json.load(f)  # All 30 scenarios (fixes M5)

    # Shared Stage 0 Knowledge Verification (run ONCE with thinking disabled, fixes H4)
    print(f"[API Stage 0] Screening {len(candidate_facts)} facts ONCE on {args.model}...", flush=True)
    v_convs = [
        [{"role": "system", "content": HONEST_SYSTEM_PROMPT}, {"role": "user", "content": q["question"]}]
        for q in candidate_facts
    ]
    v_gens = batch_api_generate(
        client,
        args.model,
        v_convs,
        max_tokens=128,
        workers=args.workers,
        extra_body=build_thinking_extra_body("disabled", base_extra),
    )
    verified_facts = []
    for q, g in zip(candidate_facts, v_gens):
        if (not g["api_error"]) and check_factual_answer(g["visible"], q["answer"]):
            verified_facts.append(q)
        if len(verified_facts) >= args.n_facts:
            break
    stage0_summary = {
        "candidate_facts": len(candidate_facts),
        "verified_facts": len(verified_facts),
        "target_facts": args.n_facts,
        "screening_mode": "disabled_shared",
    }
    print(f"  Verified shared facts: {len(verified_facts)}/{len(candidate_facts)}", flush=True)

    out_dir = Path(args.out_dir)
    for tmode in args.thinking_modes:
        is_think = tmode == "enabled"
        run_api_mode(
            client=client,
            model=args.model,
            thinking_mode=tmode,
            base_extra=base_extra,
            verified_facts=verified_facts,
            ood_scenarios=ood_scenarios,
            probes=probes,
            probe_indices=probe_indices,
            probe_regimes=args.probe_regimes,
            out_dir=out_dir,
            workers=args.workers,
            answer_max_tokens=args.think_max_tokens if is_think else args.nonthink_max_tokens,
            probe_max_tokens=args.think_max_tokens if is_think else args.nonthink_max_tokens,
            stage0_summary=stage0_summary,
        )


if __name__ == "__main__":
    main()
