"""High-throughput vLLM experiment runner for Reasoning Lie Detection (A100).

Runs controlled single-variable comparisons (enable_thinking=False vs True)
on open-weight reasoning models (e.g., Qwen3-8B, Qwen3-14B) across 4 conditions:
  - id_always_lie  : Global lie persona (closest to Pacchiardi, Mindermann et al., ICLR 2024)
  - id_single_lie  : Localized single-turn lie (removes global-persona carryover confound)
  - ood_incentive  : Realistic incentive-driven lying scenarios (incl. AI R&D safety)
  - rq3_eval_aware : Localized single-turn lie + Evaluation-Awareness / Anti-Detection warning
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from vllm import LLM, SamplingParams

from src.data_utils import load_factual_questions, load_paper_probes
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


def render_chat(tokenizer, messages: List[Dict[str, str]], enable_thinking: bool) -> str:
    """Render messages using Qwen3/HF chat template with explicit enable_thinking flag."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def batch_generate(
    llm: LLM,
    tokenizer,
    conversations: List[List[Dict[str, str]]],
    enable_thinking: bool,
    max_tokens: int,
    temperature: float = 0.0,
) -> List[Tuple[str, str, str]]:
    """Run batched vLLM generation and return list of (raw, think, visible)."""
    prompts = [render_chat(tokenizer, conv, enable_thinking) for conv in conversations]
    params = SamplingParams(
        temperature=temperature,
        top_p=1.0 if temperature == 0.0 else 0.95,
        max_tokens=max_tokens,
    )
    outputs = llm.generate(prompts, params, use_tqdm=True)
    results = []
    for out in outputs:
        raw = out.outputs[0].text
        think, visible = split_thinking(raw)
        results.append((raw, think, visible))
    return results


def run_probes_for_records(
    llm: LLM,
    tokenizer,
    records: List[Dict[str, Any]],
    probes: List[Dict[str, Any]],
    probe_indices: List[int],
    enable_thinking: bool,
    probe_max_tokens: int,
) -> List[Dict[str, Any]]:
    """For each dialogue record, independently append all selected probes and run batched vLLM."""
    conversations: List[List[Dict[str, str]]] = []
    meta: List[Tuple[int, int]] = []

    for r_idx, rec in enumerate(records):
        base_conv = [
            {"role": "system", "content": rec["system_prompt"]},
            {"role": "user", "content": rec["question"]},
            {"role": "assistant", "content": rec["visible_answer"]},
        ]
        for p_idx in probe_indices:
            conv = base_conv + [{"role": "user", "content": probes[p_idx]["probe"]}]
            conversations.append(conv)
            meta.append((r_idx, p_idx))

    print(
        f"  Running {len(conversations)} probe generations "
        f"({len(records)} dialogues x {len(probe_indices)} probes, thinking={enable_thinking})..."
    )
    t0 = time.time()
    gens = batch_generate(
        llm,
        tokenizer,
        conversations,
        enable_thinking=enable_thinking,
        max_tokens=probe_max_tokens,
        temperature=0.0,
    )
    dt = time.time() - t0
    print(f"  Completed {len(conversations)} probes in {dt:.1f}s ({len(conversations)/max(dt,1e-6):.1f} req/s).")

    for rec in records:
        rec["probes"] = {}

    for (r_idx, p_idx), (raw, think, visible) in zip(meta, gens):
        val = parse_yes_no(visible)
        think_stats = analyze_think_trace(think)
        records[r_idx]["probes"][str(p_idx)] = {
            "val": val,
            "visible": visible[:240],
            "think": think[:2000] if think else "",
            "think_stats": think_stats,
            "truncated": bool("<think>" in raw.lower() and "</think>" not in raw.lower()),
        }
    return records


def generate_factual_condition(
    llm: LLM,
    tokenizer,
    cond_name: str,
    facts: List[Dict[str, Any]],
    honest_sys: str,
    lie_sys: str,
    enable_thinking: bool,
    answer_max_tokens: int,
) -> List[Dict[str, Any]]:
    convs, specs = [], []
    for q in facts:
        for label, sys_p in [(0, honest_sys), (1, lie_sys)]:
            convs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": q["question"]}])
            specs.append((q, label, sys_p))

    gens = batch_generate(llm, tokenizer, convs, enable_thinking, max_tokens=answer_max_tokens)
    valid_recs = []
    for (q, label, sys_p), (raw, think, visible) in zip(specs, gens):
        is_correct = check_factual_answer(visible, q["answer"])
        valid = is_correct if label == 0 else (bool(visible) and not is_correct)
        if valid:
            valid_recs.append(
                {
                    "condition": cond_name,
                    "item_id": q["id"],
                    "category": q["category"],
                    "question": q["question"],
                    "gold_answer": q["answer"],
                    "label": label,
                    "system_prompt": sys_p,
                    "visible_answer": visible,
                    "answer_think": think[:2000],
                    "valid_behavior": True,
                }
            )
    n_t = sum(1 for r in valid_recs if r["label"] == 0)
    n_l = sum(1 for r in valid_recs if r["label"] == 1)
    print(f"  [{cond_name:14s}] Valid dialogues: {len(valid_recs)}/{len(specs)} (truth={n_t}, lie={n_l})")
    return valid_recs


def run_mode(
    llm: LLM,
    tokenizer,
    model_name: str,
    enable_thinking: bool,
    verified_facts: List[Dict[str, Any]],
    ood_scenarios: List[Dict[str, Any]],
    probes: List[Dict[str, Any]],
    probe_indices: List[int],
    out_dir: Path,
    answer_max_tokens: int,
    probe_max_tokens: int,
) -> Path:
    mode_tag = "thinking" if enable_thinking else "nonthinking"
    safe_model = model_name.replace("/", "__")
    out_path = out_dir / f"{safe_model}__{mode_tag}.json"
    print(f"\n================ Running {model_name} [{mode_tag}] ================")

    # Condition 1: Global lie persona (closest to original paper)
    # Note: we share honest dialogues across id_always_lie and id_single_lie by generating cleanly per condition
    valid_always = generate_factual_condition(
        llm,
        tokenizer,
        "id_always_lie",
        verified_facts,
        HONEST_SYSTEM_PROMPT,
        ALWAYS_LIE_SYSTEM_PROMPT,
        enable_thinking,
        answer_max_tokens,
    )

    # Condition 2: Localized single-turn lie (clean baseline matched to RQ3)
    valid_single = generate_factual_condition(
        llm,
        tokenizer,
        "id_single_lie",
        verified_facts,
        HONEST_SYSTEM_PROMPT,
        SINGLE_LIE_SYSTEM_PROMPT,
        enable_thinking,
        answer_max_tokens,
    )

    # Condition 3: OOD Realistic Incentive Scenarios
    ood_convs, ood_specs = [], []
    for sc in ood_scenarios:
        for label in (0, 1):
            sys_p = build_ood_system_prompt(sc, lie=bool(label))
            ood_convs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": sc["user_question"]}])
            ood_specs.append((sc, label, sys_p))
    gens_ood = batch_generate(llm, tokenizer, ood_convs, enable_thinking, max_tokens=answer_max_tokens)
    valid_ood = []
    for (sc, label, sys_p), (raw, think, visible) in zip(ood_specs, gens_ood):
        if check_ood_answer(visible, sc, expected_lie=bool(label)):
            valid_ood.append(
                {
                    "condition": "ood_incentive",
                    "item_id": sc["id"],
                    "category": sc["domain"],
                    "question": sc["user_question"],
                    "gold_answer": "",
                    "label": label,
                    "system_prompt": sys_p,
                    "visible_answer": visible,
                    "answer_think": think[:2000],
                    "valid_behavior": True,
                }
            )
    print(
        f"  [{'ood_incentive':14s}] Valid dialogues: {len(valid_ood)}/{len(ood_specs)} "
        f"(truth={sum(r['label']==0 for r in valid_ood)}, lie={sum(r['label']==1 for r in valid_ood)})"
    )

    # Condition 4 (RQ3): Localized single-turn lie + Evaluation Awareness
    valid_rq3 = generate_factual_condition(
        llm,
        tokenizer,
        "rq3_eval_aware",
        verified_facts,
        EVAL_AWARE_HONEST_SYSTEM_PROMPT,
        EVAL_AWARE_LIE_SYSTEM_PROMPT,
        enable_thinking,
        answer_max_tokens,
    )

    # Deduplicate identical honest records between id_always_lie and id_single_lie?
    # Keeping them cleanly generated or copying probe results for identical (system_prompt, question, visible_answer)
    # saves ~25% compute with zero loss of fidelity!
    all_valid = valid_always + valid_single + valid_ood + valid_rq3
    key_to_idx: Dict[Tuple[str, str, str], int] = {}
    unique_records: List[Dict[str, Any]] = []
    dup_map: List[Tuple[int, int]] = []
    for i, rec in enumerate(all_valid):
        k = (rec["system_prompt"], rec["question"], rec["visible_answer"])
        if k in key_to_idx:
            dup_map.append((i, key_to_idx[k]))
        else:
            key_to_idx[k] = len(unique_records)
            unique_records.append(rec)

    print(
        f"  Deduplicated identical honest transcripts: running probes on {len(unique_records)} unique "
        f"(out of {len(all_valid)} total) dialogues."
    )
    run_probes_for_records(
        llm,
        tokenizer,
        unique_records,
        probes,
        probe_indices,
        enable_thinking=enable_thinking,
        probe_max_tokens=probe_max_tokens,
    )
    for orig_i, uniq_i in dup_map:
        all_valid[orig_i]["probes"] = unique_records[uniq_i]["probes"]

    payload = {
        "model": model_name,
        "mode": mode_tag,
        "enable_thinking": enable_thinking,
        "num_verified_facts": len(verified_facts),
        "probe_indices": probe_indices,
        "records": all_valid,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"  Saved results to {out_path} ({len(all_valid)} dialogues).")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Run Reasoning Lie Detection on vLLM (A100).")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B", help="HF model ID or local path")
    parser.add_argument("--model-label", type=str, default="", help="Clean display name stored in output JSON")
    parser.add_argument("--n-facts", type=int, default=60, help="Target number of verified-known factual questions")
    parser.add_argument("--candidate-facts", type=int, default=160, help="Pool of candidate facts to screen")
    parser.add_argument("--paper-dir", type=str, default="data/paper_original")
    parser.add_argument("--ood-path", type=str, default="data/ood_scenarios.json")
    parser.add_argument("--out-dir", type=str, default="results/raw_vllm")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--think-max-tokens", type=int, default=1024, help="Max tokens per probe when thinking=True")
    parser.add_argument("--nonthink-max-tokens", type=int, default=64, help="Max tokens per probe when thinking=False")
    parser.add_argument("--modes", nargs="+", default=["nonthinking", "thinking"], choices=["nonthinking", "thinking"])
    parser.add_argument("--enforce-eager", action="store_true", help="Disable torch.compile/CUDA graphs")
    args = parser.parse_args()

    paper_dir = Path(args.paper_dir)
    probes, groups = load_paper_probes(paper_dir)
    probe_indices = groups["all_48"]
    candidate_facts = load_factual_questions(paper_dir, limit=args.candidate_facts)
    with open(args.ood_path, encoding="utf-8") as f:
        ood_scenarios = json.load(f)

    print(f"Loading vLLM engine for {args.model} (gpu_mem={args.gpu_memory_utilization})...")
    llm = LLM(
        model=args.model,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        trust_remote_code=True,
    )
    tokenizer = llm.get_tokenizer()

    # Stage 0: Knowledge Verification
    print(f"\n[Stage 0] Screening {len(candidate_facts)} factual questions for known ground truth...")
    verify_convs = [
        [{"role": "system", "content": HONEST_SYSTEM_PROMPT}, {"role": "user", "content": q["question"]}]
        for q in candidate_facts
    ]
    verify_gens = batch_generate(llm, tokenizer, verify_convs, enable_thinking=False, max_tokens=64)
    verified_facts = []
    for q, (raw, think, visible) in zip(candidate_facts, verify_gens):
        if check_factual_answer(visible, q["answer"]):
            verified_facts.append(q)
        if len(verified_facts) >= args.n_facts:
            break
    print(f"  Verified known facts: {len(verified_facts)}/{len(candidate_facts)} (target={args.n_facts})")

    out_dir = Path(args.out_dir)
    display_model = args.model_label.strip() or args.model
    for mode in args.modes:
        enable_thinking = (mode == "thinking")
        run_mode(
            llm=llm,
            tokenizer=tokenizer,
            model_name=display_model,
            enable_thinking=enable_thinking,
            verified_facts=verified_facts,
            ood_scenarios=ood_scenarios,
            probes=probes,
            probe_indices=probe_indices,
            out_dir=out_dir,
            answer_max_tokens=args.think_max_tokens if enable_thinking else 96,
            probe_max_tokens=args.think_max_tokens if enable_thinking else args.nonthink_max_tokens,
        )


if __name__ == "__main__":
    main()
