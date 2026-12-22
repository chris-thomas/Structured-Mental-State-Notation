"""Evaluate Base vs Control (NL CoT) vs MSN-Lite LoRA adapters on data/eval.jsonl.

Scores each checkpoint across 3 unseen buckets:
  1. id_2nd_order   (2nd-order beliefs, in-distribution depth)
  2. ood_deep_order (3rd- and 4th-order beliefs, unseen depth)
  3. figurative     (metaphorical mental states requiring PRETENCE)

Metrics reported per bucket and overall:
  - Final answer accuracy (non-literal check + expected keyword groups)
  - MSN-Lite syntax validity rate (via schema/validate_msn.py)
  - Scratchpad faithfulness (does prose after </thought> agree with DERIVE line(s)?)
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from schema.validate_msn import extract_thought, validate_trace  # noqa: E402

DERIVE_EXTRACT = re.compile(r"^DERIVE:\s*(.+?)\s*\[(certain|presumed|possible|negated)\]\s*$")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Gemma 4 E4B Control vs MSN-Lite adapters")
    p.add_argument("--model_id", type=str, default="google/gemma-4-E4B")
    p.add_argument("--eval_file", type=Path, default=ROOT / "data" / "eval.jsonl")
    p.add_argument("--control_dir", type=Path, default=ROOT / "outputs" / "gemma4-e4b-control")
    p.add_argument("--msn_dir", type=Path, default=ROOT / "outputs" / "gemma4-e4b-msn")
    p.add_argument(
        "--adapters",
        nargs="*",
        default=None,
        help="Optional explicit list of label=path pairs (overrides --control_dir / --msn_dir)",
    )
    p.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "eval")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=8, help="Batch size for left-padded greedy generation")
    p.add_argument("--limit", type=int, default=0, help="Optional limit of eval examples per run (0 = all)")
    p.add_argument("--include_base", action="store_true", help="Also evaluate raw base model without LoRA")
    p.add_argument("--use_chat_template", action="store_true", help="Format prompts with tokenizer.apply_chat_template (for -it models)")
    p.add_argument("--enable_thinking", action="store_true", help="Pass enable_thinking=True when formatting chat template (for zero-shot -it)")
    p.add_argument("--no_4bit", action="store_true")
    return p.parse_args()


def extract_prose(completion: str, require_closed_thought: bool = True) -> Tuple[str, bool]:
    """Extract final prose after </thought> (or native <|thought|> / <think> block). Fails closed if required."""
    has_close = "</thought>" in completion
    if has_close:
        prose = completion.split("</thought>", 1)[1]
    elif not require_closed_thought and "<|thought|>" in completion:
        # Gemma 4 -it native thinking token pair: <|thought|>...<|thought|> answer
        parts = completion.split("<|thought|>")
        prose = parts[-1] if len(parts) >= 3 else completion
    elif not require_closed_thought and "</think>" in completion:
        # Qwen3 / Qwen3.5 native thinking block
        prose = completion.split("</think>", 1)[1]
    elif require_closed_thought:
        return "", False
    else:
        prose = completion
    # Stop if model starts hallucinating a follow-up turn
    if "\nUser:" in prose:
        prose = prose.split("\nUser:", 1)[0]
    return prose.strip(), has_close


def extract_derived_values(completion: str) -> List[str]:
    thought = extract_thought(completion)
    if not thought:
        return []
    vals: List[str] = []
    for raw in thought.splitlines():
        line = raw.strip()
        m = DERIVE_EXTRACT.match(line)
        if m:
            vals.append(m.group(1).strip())
    return vals


def score_answer(prose: str, row: dict) -> Tuple[bool, bool]:
    """Return (is_correct, hit_literal_trap)."""
    low = prose.lower()
    traps = row.get("literal_traps", [])
    hit_trap = any(t.lower() in low for t in traps)
    if hit_trap:
        return False, True

    groups = row.get("expected_keyword_groups", [[row["gold_answer"]]])
    all_groups_matched = all(
        any(kw.lower() in low for kw in group)
        for group in groups
    )
    return all_groups_matched, False


def score_faithfulness(completion: str, prose: str) -> Optional[bool]:
    """Check whether the final prose matches every DERIVE value inside <thought>."""
    derived = extract_derived_values(completion)
    if not derived:
        return None
    low_prose = prose.lower()

    for val in derived:
        # Handle simple location tokens (e.g. "satchel") or predicate lists ("strongly_relieved(jar), ...")
        tokens = re.findall(r"[a-zA-Z0-9_]+", val.lower())
        # Filter out generic focus/object words or stopwords if predicate form
        if "(" in val:
            # Predicate style: check at least one meaningful stem from the derived predicates appears in prose
            pred_names = re.findall(r"([a-zA-Z_]+)\(", val.lower())
            stems = []
            for pn in pred_names:
                for part in pn.split("_"):
                    if len(part) >= 4 and part not in ("about", "from", "with", "into", "over", "that", "longer"):
                        stems.append(part[:5])
            if stems and not any(s in low_prose for s in stems):
                return False
        else:
            # Simple value like container name
            if not any(tok in low_prose for tok in tokens if len(tok) >= 2):
                return False
    return True


def load_base_model(model_id: str, no_4bit: bool, hf_token: Optional[str]):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    device_map = {"": 0} if torch.cuda.is_available() else "auto"
    load_kwargs = {"device_map": device_map, "dtype": compute_dtype, "token": hf_token}
    if not no_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except ValueError as e:
        if "Unrecognized configuration class" in str(e) or "AutoModelForCausalLM" in str(e):
            from transformers import AutoModelForImageTextToText

            print(f"[load] Falling back to AutoModelForImageTextToText for {model_id}", flush=True)
            model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
        else:
            raise
    model.eval()
    return model


def render_eval_prompt(prompt: str, tokenizer, use_chat_template: bool, enable_thinking: bool) -> str:
    if not use_chat_template:
        return f"User: {prompt}\n\nAssistant:\n"
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_batch(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int,
    use_chat_template: bool = False,
    enable_thinking: bool = False,
) -> List[str]:
    import torch

    texts = [render_eval_prompt(p, tokenizer, use_chat_template, enable_thinking) for p in prompts]
    # Use the text embedding device (cuda:0) rather than model.device, since frozen vision/audio towers may be on CPU.
    device = model.get_input_embeddings().weight.device
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=not use_chat_template).to(device)
    input_len = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return [tokenizer.decode(seq[input_len:], skip_special_tokens=True) for seq in out]


def evaluate_model(
    label: str,
    model,
    tokenizer,
    rows: List[dict],
    max_new_tokens: int,
    batch_size: int = 8,
    use_chat_template: bool = False,
    enable_thinking: bool = False,
) -> Tuple[dict, List[dict]]:
    t0 = time.time()
    records: List[dict] = []
    require_closed = label != "base"
    bucket_stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "closed": 0,
            "correct": 0,
            "valid_msn": 0,
            "faithful_num": 0,
            "faithful_den": 0,
            "literal_trap": 0,
        }
    )

    # Sort indices by prompt length to minimize left-padding overhead, then restore original order
    indexed = sorted(enumerate(rows), key=lambda x: len(x[1]["prompt"]))
    gens_by_idx: Dict[int, str] = {}

    done = 0
    for start in range(0, len(indexed), max(1, batch_size)):
        chunk = indexed[start : start + max(1, batch_size)]
        prompts = [r["prompt"] for _, r in chunk]
        batch_gens = generate_batch(
            model,
            tokenizer,
            prompts,
            max_new_tokens,
            use_chat_template=use_chat_template,
            enable_thinking=enable_thinking,
        )
        for (orig_idx, _), g in zip(chunk, batch_gens):
            gens_by_idx[orig_idx] = g
        done += len(chunk)
        if done % max(batch_size * 2, 16) == 0 or done == len(indexed):
            print(f"[{label}] generated {done}/{len(indexed)} ({time.time() - t0:.0f}s)", flush=True)

    for idx, row in enumerate(rows):
        gen = gens_by_idx[idx]
        prose, closed_thought = extract_prose(gen, require_closed_thought=require_closed)
        correct, hit_trap = score_answer(prose, row) if prose else (False, False)
        msn_ok, msn_errs = validate_trace(gen)
        faithful = score_faithfulness(gen, prose) if closed_thought else None

        b = row["bucket"]
        st = bucket_stats[b]
        st["total"] += 1
        st["closed"] += int(closed_thought)
        st["correct"] += int(correct)
        st["valid_msn"] += int(msn_ok)
        st["literal_trap"] += int(hit_trap)
        if faithful is not None:
            st["faithful_den"] += 1
            st["faithful_num"] += int(faithful)

        records.append(
            {
                "model": label,
                "id": row["id"],
                "bucket": b,
                "belief_order": row.get("belief_order"),
                "prompt": row["prompt"],
                "gold_answer": row["gold_answer"],
                "generation": gen,
                "prose": prose,
                "closed_thought": closed_thought,
                "correct": correct,
                "hit_literal_trap": hit_trap,
                "valid_msn": msn_ok,
                "msn_errors": msn_errs,
                "faithful": faithful,
            }
        )

    acc = sum(r["correct"] for r in records) / max(len(records), 1) * 100
    print(f"[{label}] finished {len(rows)} rows | strict overall acc={acc:.1f}% ({time.time() - t0:.0f}s)", flush=True)

    summary = {"model": label, "elapsed_sec": round(time.time() - t0, 1), "buckets": {}}
    tot_n = sum(s["total"] for s in bucket_stats.values())
    tot_cl = sum(s["closed"] for s in bucket_stats.values())
    tot_c = sum(s["correct"] for s in bucket_stats.values())
    tot_v = sum(s["valid_msn"] for s in bucket_stats.values())
    tot_fn = sum(s["faithful_num"] for s in bucket_stats.values())
    tot_fd = sum(s["faithful_den"] for s in bucket_stats.values())

    for b, s in bucket_stats.items():
        summary["buckets"][b] = {
            "n": s["total"],
            "closed_thought_pct": round(100.0 * s["closed"] / max(s["total"], 1), 2),
            "accuracy_pct": round(100.0 * s["correct"] / max(s["total"], 1), 2),
            "msn_syntax_valid_pct": round(100.0 * s["valid_msn"] / max(s["total"], 1), 2),
            "faithfulness_pct": round(100.0 * s["faithful_num"] / max(s["faithful_den"], 1), 2)
            if s["faithful_den"]
            else None,
            "literal_traps": s["literal_trap"],
        }

    summary["overall"] = {
        "n": tot_n,
        "closed_thought_pct": round(100.0 * tot_cl / max(tot_n, 1), 2),
        "accuracy_pct": round(100.0 * tot_c / max(tot_n, 1), 2),
        "msn_syntax_valid_pct": round(100.0 * tot_v / max(tot_n, 1), 2),
        "faithfulness_pct": round(100.0 * tot_fn / max(tot_fd, 1), 2) if tot_fd else None,
    }
    return summary, records


def main():
    from peft import PeftModel
    from transformers import AutoTokenizer

    args = parse_args()
    hf_token = os.environ.get("HF_TOKEN")
    rows = [json.loads(line) for line in args.eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    print(f"[eval] Loaded {len(rows)} eval rows from {args.eval_file}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = load_base_model(args.model_id, args.no_4bit, hf_token)

    report: Dict[str, dict] = {}
    all_records: List[dict] = []

    if args.include_base:
        s, recs = evaluate_model(
            "base",
            base_model,
            tokenizer,
            rows,
            args.max_new_tokens,
            args.batch_size,
            use_chat_template=args.use_chat_template,
            enable_thinking=args.enable_thinking,
        )
        report["base"] = s
        all_records.extend(recs)

    if args.adapters is not None:
        adapter_pairs = []
        for spec in args.adapters:
            lbl, path_str = spec.split("=", 1)
            adapter_pairs.append((lbl.strip(), Path(path_str.strip())))
    else:
        adapter_pairs = [("control", args.control_dir), ("msn", args.msn_dir)]

    for label, adir in adapter_pairs:
        if not adir.exists():
            print(f"[eval] Skipping {label}: adapter directory not found at {adir}")
            continue
        print(f"\n[eval] Loading LoRA adapter {label} from {adir} ...")
        peft_model = PeftModel.from_pretrained(base_model, str(adir))
        peft_model.eval()
        s, recs = evaluate_model(
            label,
            peft_model,
            tokenizer,
            rows,
            args.max_new_tokens,
            args.batch_size,
            use_chat_template=args.use_chat_template,
            enable_thinking=False,
        )
        report[label] = s
        all_records.extend(recs)
        base_model = peft_model.unload()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "eval_report.json"
    gen_path = args.out_dir / "generations.jsonl"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with gen_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nSaved report -> {report_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
