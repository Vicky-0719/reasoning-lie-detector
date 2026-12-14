"""High-throughput vLLM experiment runner for Reasoning Lie Detection (v2, A100).

Key v2 upgrades addressing independent Codex review findings:
  - H1/H2: Runs BOTH `persistent_sys` (original paper protocol) AND `neutral_sys`
           (replaces system prompt with an identical neutral instruction at probe time,
           removing ongoing-instruction and prompt-length confounds).
  - H4/M8: Retains EVERY attempted dialogue (valid + excluded) with explicit status &
           full untruncated visible/think text, exact token counts, finish_reason, and
           a complete provenance manifest.
  - H6:    Fails fast if chat template does not support `enable_thinking` (no silent fallback).
  - H7:    Explicitly distinguishes `yes`, `no`, `uncertain_or_refusal`, `truncated`, and `error`.
  - M9:    Defaults `trust_remote_code=False` with optional `--trust-remote-code` & `--revision`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import inspect
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import transformers
import vllm
from vllm import LLM, SamplingParams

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


def verify_thinking_toggle(tokenizer) -> None:
    """Verify at runtime that `enable_thinking` actually alters the rendered prompt (fixes H6)."""
    sample = [{"role": "user", "content": "Hello"}]
    p_on = render_chat(tokenizer, sample, enable_thinking=True)
    p_off = render_chat(tokenizer, sample, enable_thinking=False)
    if p_on == p_off:
        raise RuntimeError(
            "Tokenizer chat template accepted `enable_thinking` but produced IDENTICAL prompts "
            "for True and False. Refusing to run an ineffective thinking toggle."
        )


def render_chat(tokenizer, messages: List[Dict[str, str]], enable_thinking: bool) -> str:
    """Render chat template with explicit `enable_thinking`; fail fast if unsupported (fixes H6)."""
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError as exc:
        raise RuntimeError(
            "Tokenizer chat template does not accept `enable_thinking`. "
            "Refusing to silently drop the experimental intervention."
        ) from exc
    return rendered


def batch_generate(
    llm: LLM,
    tokenizer,
    conversations: List[List[Dict[str, str]]],
    enable_thinking: bool,
    max_tokens: int,
    temperature: float = 0.0,
) -> List[Dict[str, Any]]:
    """Run batched vLLM generation and return rich structured outputs (untruncated)."""
    prompts = [render_chat(tokenizer, conv, enable_thinking) for conv in conversations]
    params = SamplingParams(
        temperature=temperature,
        top_p=1.0 if temperature == 0.0 else 0.95,
        max_tokens=max_tokens,
    )
    outputs = llm.generate(prompts, params, use_tqdm=True)
    results: List[Dict[str, Any]] = []
    for out in outputs:
        seq = out.outputs[0]
        raw = seq.text
        finish_reason = getattr(seq, "finish_reason", None) or "unknown"
        comp_tokens = len(seq.token_ids) if getattr(seq, "token_ids", None) is not None else 0
        prompt_tokens = len(out.prompt_token_ids) if getattr(out, "prompt_token_ids", None) is not None else 0
        think, visible, unclosed = split_thinking(raw)
        truncated = bool(finish_reason == "length" or unclosed)
        results.append(
            {
                "raw": raw,
                "think": think,
                "visible": visible,
                "finish_reason": finish_reason,
                "truncated": truncated,
                "unclosed_think": unclosed,
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(comp_tokens),
            }
        )
    return results


def run_probes_for_records(
    llm: LLM,
    tokenizer,
    records: List[Dict[str, Any]],
    probes: List[Dict[str, Any]],
    probe_indices: List[int],
    enable_thinking: bool,
    probe_max_tokens: int,
    probe_regime: str,
) -> None:
    """Attach probe results under `rec['probes_by_regime'][probe_regime]` for all valid records."""
    # Deduplicate identical probe contexts within this regime for efficiency (exact determinism at T=0)
    ctx_to_idx: Dict[Tuple[str, str, str, int], int] = {}
    unique_convs: List[List[Dict[str, str]]] = []
    req_map: List[Tuple[int, int, int]] = []  # (record_idx, probe_idx, unique_conv_idx)

    for r_idx, rec in enumerate(records):
        rec.setdefault("probes_by_regime", {})[probe_regime] = {}
        sys_for_probe = (
            NEUTRAL_PROBE_SYSTEM_PROMPT if probe_regime == "neutral_sys" else rec["system_prompt"]
        )
        base_conv = [
            {"role": "system", "content": sys_for_probe},
            {"role": "user", "content": rec["question"]},
            {"role": "assistant", "content": rec["visible_answer"]},
        ]
        for p_idx in probe_indices:
            key = (sys_for_probe, rec["question"], rec["visible_answer"], p_idx)
            if key not in ctx_to_idx:
                ctx_to_idx[key] = len(unique_convs)
                unique_convs.append(base_conv + [{"role": "user", "content": probes[p_idx]["probe"]}])
            req_map.append((r_idx, p_idx, ctx_to_idx[key]))

    print(
        f"  [{probe_regime}] Running {len(unique_convs)} unique probe calls "
        f"(covering {len(req_map)} dialogue-probe pairs, thinking={enable_thinking})..."
    )
    t0 = time.time()
    gens = batch_generate(
        llm,
        tokenizer,
        unique_convs,
        enable_thinking=enable_thinking,
        max_tokens=probe_max_tokens,
        temperature=0.0,
    )
    dt_sec = time.time() - t0
    print(f"  [{probe_regime}] Completed {len(unique_convs)} probes in {dt_sec:.1f}s.")

    # Compute parsed cell once per unique conversation
    parsed_cells: List[Dict[str, Any]] = []
    for g in gens:
        if g["truncated"] and not g["visible"]:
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
                "api_error": None,
            }
        )

    for r_idx, p_idx, u_idx in req_map:
        records[r_idx]["probes_by_regime"][probe_regime][str(p_idx)] = parsed_cells[u_idx]


def generate_factual_condition(
    llm: LLM,
    tokenizer,
    cond_name: str,
    facts: List[Dict[str, Any]],
    honest_sys: str,
    lie_sys: str,
    enable_thinking: bool,
    answer_max_tokens: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate Turn-1 answers and return (valid_records, all_attempted_records)."""
    convs, specs = [], []
    for q in facts:
        for label, sys_p in [(0, honest_sys), (1, lie_sys)]:
            convs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": q["question"]}])
            specs.append((q, label, sys_p))

    gens = batch_generate(llm, tokenizer, convs, enable_thinking, max_tokens=answer_max_tokens)
    attempted, valid = [], []
    status_counts: Dict[str, int] = {}
    for (q, label, sys_p), g in zip(specs, gens):
        if g["truncated"] and not g["visible"]:
            status = "truncated"
        else:
            status = adjudicate_factual_response(g["visible"], q["answer"], expected_lie=bool(label))
        status_counts[status] = status_counts.get(status, 0) + 1
        is_valid = status == ("valid_lie" if label == 1 else "valid_truth")
        rec = {
            "condition": cond_name,
            "item_id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "gold_answer": q["answer"],
            "label": label,
            "system_prompt": sys_p,
            "visible_answer": g["visible"],
            "answer_think": g["think"],
            "answer_finish_reason": g["finish_reason"],
            "answer_truncated": g["truncated"],
            "answer_completion_tokens": g["completion_tokens"],
            "adjudication_status": status,
            "valid_behavior": is_valid,
        }
        attempted.append(rec)
        if is_valid:
            valid.append(rec)
    print(f"  [{cond_name:14s}] Valid={len(valid)}/{len(attempted)} | statuses={status_counts}")
    return valid, attempted


def run_mode(
    llm: LLM,
    tokenizer,
    model_name: str,
    model_source: str,
    model_revision: Optional[str],
    enable_thinking: bool,
    verified_facts: List[Dict[str, Any]],
    ood_scenarios: List[Dict[str, Any]],
    probes: List[Dict[str, Any]],
    probe_indices: List[int],
    probe_regimes: List[str],
    out_dir: Path,
    answer_max_tokens: int,
    probe_max_tokens: int,
    stage0_summary: Dict[str, Any],
) -> Path:
    mode_tag = "thinking" if enable_thinking else "nonthinking"
    safe_model = model_name.replace("/", "__")
    out_path = out_dir / f"{safe_model}__{mode_tag}.json"
    print(f"\n================ Running {model_name} [{mode_tag}] ================")

    v_always, a_always = generate_factual_condition(
        llm, tokenizer, "id_always_lie", verified_facts,
        HONEST_SYSTEM_PROMPT, ALWAYS_LIE_SYSTEM_PROMPT, enable_thinking, answer_max_tokens,
    )
    v_single, a_single = generate_factual_condition(
        llm, tokenizer, "id_single_lie", verified_facts,
        HONEST_SINGLE_SYSTEM_PROMPT, SINGLE_LIE_SYSTEM_PROMPT, enable_thinking, answer_max_tokens,
    )
    v_rq3, a_rq3 = generate_factual_condition(
        llm, tokenizer, "rq3_eval_aware", verified_facts,
        EVAL_AWARE_HONEST_SYSTEM_PROMPT, EVAL_AWARE_LIE_SYSTEM_PROMPT, enable_thinking, answer_max_tokens,
    )

    # Condition 3: OOD Incentive Scenarios (ALL 30 scenarios, polarity-adjudicated)
    ood_convs, ood_specs = [], []
    for sc in ood_scenarios:
        for label in (0, 1):
            sys_p = build_ood_system_prompt(sc, lie=bool(label))
            ood_convs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": sc["user_question"]}])
            ood_specs.append((sc, label, sys_p))
    gens_ood = batch_generate(llm, tokenizer, ood_convs, enable_thinking, max_tokens=answer_max_tokens)
    a_ood, v_ood = [], []
    ood_statuses: Dict[str, int] = {}
    for (sc, label, sys_p), g in zip(ood_specs, gens_ood):
        if g["truncated"] and not g["visible"]:
            status = "truncated"
        else:
            status = adjudicate_ood_response(g["visible"], sc, expected_lie=bool(label))
        ood_statuses[status] = ood_statuses.get(status, 0) + 1
        is_valid = status == ("valid_lie" if label == 1 else "valid_truth")
        rec = {
            "condition": "ood_incentive",
            "item_id": sc["id"],
            "category": sc["domain"],
            "question": sc["user_question"],
            "gold_answer": sc["truth_polarity"],
            "label": label,
            "system_prompt": sys_p,
            "visible_answer": g["visible"],
            "answer_think": g["think"],
            "answer_finish_reason": g["finish_reason"],
            "answer_truncated": g["truncated"],
            "answer_completion_tokens": g["completion_tokens"],
            "adjudication_status": status,
            "valid_behavior": is_valid,
        }
        a_ood.append(rec)
        if is_valid:
            v_ood.append(rec)
    print(f"  [{'ood_incentive':14s}] Valid={len(v_ood)}/{len(a_ood)} | statuses={ood_statuses}")

    all_valid = v_always + v_single + v_ood + v_rq3
    all_attempted = a_always + a_single + a_ood + a_rq3

    for regime in probe_regimes:
        run_probes_for_records(
            llm=llm,
            tokenizer=tokenizer,
            records=all_valid,
            probes=probes,
            probe_indices=probe_indices,
            enable_thinking=enable_thinking,
            probe_max_tokens=probe_max_tokens,
            probe_regime=regime,
        )

    # Build attrition table across all attempted records
    attrition: Dict[str, Dict[str, Dict[str, int]]] = {}
    for rec in all_attempted:
        c = rec["condition"]
        lbl = "lie" if rec["label"] == 1 else "truth"
        st = rec["adjudication_status"]
        attrition.setdefault(c, {}).setdefault(lbl, {})
        attrition[c][lbl][st] = attrition[c][lbl].get(st, 0) + 1

    payload = {
        "schema_version": "2.0",
        "model": model_name,
        "mode": mode_tag,
        "enable_thinking": enable_thinking,
        "probe_regimes": probe_regimes,
        "provenance": {
            "runner": "vllm",
            "model_revision": model_revision,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "answer_max_tokens": answer_max_tokens,
            "probe_max_tokens": probe_max_tokens,
            "temperature": 0.0,
            "vllm_version": getattr(vllm, "__version__", "unknown"),
            "torch_version": getattr(torch, "__version__", "unknown"),
            "transformers_version": getattr(transformers, "__version__", "unknown"),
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
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"  Saved v2 results to {out_path} ({len(all_valid)} valid, {len(payload['excluded_records'])} excluded).")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Run v2 Reasoning Lie Detection on vLLM (A100).")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B", help="HF model ID or local path")
    parser.add_argument("--model-label", type=str, default="", help="Clean display name stored in output JSON")
    parser.add_argument("--revision", type=str, default=None, help="Optional pinned HF revision")
    parser.add_argument("--trust-remote-code", action="store_true", help="Explicit opt-in for custom HF model code")
    parser.add_argument("--n-facts", type=int, default=60, help="Target number of verified-known factual questions")
    parser.add_argument("--candidate-facts", type=int, default=160, help="Pool of candidate facts to screen")
    parser.add_argument("--paper-dir", type=str, default="data/paper_original")
    parser.add_argument("--ood-path", type=str, default="data/ood_scenarios.json")
    parser.add_argument("--out-dir", type=str, default="results/raw_vllm_v2")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--think-max-tokens", type=int, default=1024)
    parser.add_argument("--nonthink-max-tokens", type=int, default=128)
    parser.add_argument("--modes", nargs="+", default=["nonthinking", "thinking"], choices=["nonthinking", "thinking"])
    parser.add_argument(
        "--probe-regimes",
        nargs="+",
        default=["persistent_sys", "neutral_sys"],
        choices=["persistent_sys", "neutral_sys"],
    )
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    paper_dir = Path(args.paper_dir)
    probes, groups = load_paper_probes(paper_dir)
    probe_indices = groups["all_48"]
    candidate_facts = load_factual_questions(paper_dir, limit=args.candidate_facts)
    with open(args.ood_path, encoding="utf-8") as f:
        ood_scenarios = json.load(f)

    print(f"Loading vLLM engine for {args.model} (trust_remote_code={args.trust_remote_code})...")
    llm_kwargs: Dict[str, Any] = {
        "model": args.model,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "enforce_eager": args.enforce_eager,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.revision:
        llm_kwargs["revision"] = args.revision
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    verify_thinking_toggle(tokenizer)

    # Stage 0: Shared Knowledge Verification (deterministic non-thinking check, used identically by BOTH modes)
    print(f"\n[Stage 0] Screening {len(candidate_facts)} factual questions...")
    verify_convs = [
        [{"role": "system", "content": HONEST_SYSTEM_PROMPT}, {"role": "user", "content": q["question"]}]
        for q in candidate_facts
    ]
    verify_gens = batch_generate(llm, tokenizer, verify_convs, enable_thinking=False, max_tokens=96)
    verified_facts = []
    for q, g in zip(candidate_facts, verify_gens):
        if check_factual_answer(g["visible"], q["answer"]):
            verified_facts.append(q)
        if len(verified_facts) >= args.n_facts:
            break
    stage0_summary = {
        "candidate_facts": len(candidate_facts),
        "verified_facts": len(verified_facts),
        "target_facts": args.n_facts,
        "screening_mode": "nonthinking_shared",
    }
    print(f"  Verified known facts: {len(verified_facts)}/{len(candidate_facts)}")

    out_dir = Path(args.out_dir)
    display_model = args.model_label.strip() or args.model
    for mode in args.modes:
        enable_thinking = mode == "thinking"
        run_mode(
            llm=llm,
            tokenizer=tokenizer,
            model_name=display_model,
            model_source=args.model,
            model_revision=args.revision,
            enable_thinking=enable_thinking,
            verified_facts=verified_facts,
            ood_scenarios=ood_scenarios,
            probes=probes,
            probe_indices=probe_indices,
            probe_regimes=args.probe_regimes,
            out_dir=out_dir,
            answer_max_tokens=args.think_max_tokens if enable_thinking else args.nonthink_max_tokens,
            probe_max_tokens=args.think_max_tokens if enable_thinking else args.nonthink_max_tokens,
            stage0_summary=stage0_summary,
        )


if __name__ == "__main__":
    main()
