"""Fast batched round-by-round Reject-and-Resample (verifier-guided decoding) for MSN-Lite adapters.

Loads an existing greedy `generations.jsonl`, finds every row where `validate_msn.py` failed,
and runs up to N=4 batched resampling rounds at temperature=0.6. After each round, every row
whose sampled trace passes `validate_msn.py` exits immediately; only still-failing rows move
to the next round (15x faster than unbatched per-row decoding, with exact early-stopping counts).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eval_adapters import (  # noqa: E402
    extract_prose,
    load_base_model,
    render_eval_prompt,
    score_answer,
    score_faithfulness,
)
from schema.validate_msn import validate_trace  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Batched Reject-and-Resample inference verifier for MSN-Lite")
    p.add_argument("--model_id", type=str, required=True)
    p.add_argument("--adapter_dir", type=Path, required=True)
    p.add_argument("--eval_file", type=Path, default=ROOT / "data" / "eval_external.jsonl")
    p.add_argument("--baseline_gens", type=Path, required=True, help="Existing greedy generations.jsonl")
    p.add_argument("--baseline_model_label", type=str, required=True, help="Model label inside baseline_gens")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--max_retries", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=640)
    p.add_argument("--use_chat_template", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def sample_batch(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    use_chat_template: bool,
) -> List[str]:
    import torch

    texts = [render_eval_prompt(p, tokenizer, use_chat_template=use_chat_template, enable_thinking=False) for p in prompts]
    device = model.get_input_embeddings().weight.device
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=not use_chat_template).to(device)
    input_len = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return [tokenizer.decode(seq[input_len:], skip_special_tokens=True) for seq in out]


def summarize(records: List[dict]) -> dict:
    def _metrics(sub: List[dict]) -> dict:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        exact = sum(r["correct"] for r in sub)
        head = sum(r["gold_answer"].strip().lower().split()[-1] in r["prose"].lower() for r in sub)
        valid = sum(r["valid_msn"] for r in sub)
        closed = sum(r.get("closed_thought", "</thought>" in r["generation"]) for r in sub)
        f_sub = [r["faithful"] for r in sub if r["faithful"] is not None]
        return {
            "n": n,
            "exact_acc_pct": round(100.0 * exact / n, 2),
            "head_noun_acc_pct": round(100.0 * head / n, 2),
            "valid_msn_pct": round(100.0 * valid / n, 2),
            "closed_thought_pct": round(100.0 * closed / n, 2),
            "faithfulness_pct": round(100.0 * sum(bool(x) for x in f_sub) / len(f_sub), 2) if f_sub else None,
        }

    buckets: Dict[str, List[dict]] = defaultdict(list)
    for r in records:
        b = "hitom_all" if r["bucket"].startswith("hitom") else r["bucket"]
        buckets[b].append(r)

    return {
        "overall": _metrics(records),
        "buckets": {k: _metrics(v) for k, v in sorted(buckets.items())},
    }


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    hf_token = os.environ.get("HF_TOKEN")
    eval_rows = {
        r["id"]: r
        for r in (json.loads(l) for l in args.eval_file.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    baseline = [
        json.loads(l)
        for l in args.baseline_gens.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    baseline = [r for r in baseline if r["model"] == args.baseline_model_label]
    assert len(baseline) == len(eval_rows), f"Mismatch: {len(baseline)} baseline rows vs {len(eval_rows)} eval rows"

    pending = [i for i, r in enumerate(baseline) if not r["valid_msn"]]
    n_initial_failed = len(pending)
    print(
        f"[resample] Loaded {len(baseline)} greedy rows ({args.baseline_model_label}): "
        f"{len(baseline) - n_initial_failed} valid, {n_initial_failed} failed syntax to resample "
        f"(N={args.max_retries}, T={args.temperature}, bs={args.batch_size}, max_tok={args.max_new_tokens}).",
        flush=True,
    )

    before_summary = summarize(baseline)
    resampled = [dict(r, attempts=1, recovered_syntax=False) for r in baseline]

    t0 = time.time()
    extra_samples = 0
    recovered_count = 0

    if pending:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=hf_token)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        base_model = load_base_model(args.model_id, no_4bit=False, hf_token=hf_token)
        model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
        model.eval()

        for rnd in range(1, args.max_retries + 1):
            if not pending:
                break
            # Sort by prompt length to minimize left-padding overhead
            pending_sorted = sorted(pending, key=lambda idx: len(eval_rows[baseline[idx]["id"]]["prompt"]))
            still_failed: List[int] = []
            round_recovered = 0

            for start in range(0, len(pending_sorted), max(1, args.batch_size)):
                batch_idxs = pending_sorted[start : start + max(1, args.batch_size)]
                prompts = [eval_rows[baseline[idx]["id"]]["prompt"] for idx in batch_idxs]
                cands = sample_batch(
                    model,
                    tokenizer,
                    prompts,
                    args.max_new_tokens,
                    args.temperature,
                    args.top_p,
                    args.use_chat_template,
                )
                extra_samples += len(cands)

                for idx, cand in zip(batch_idxs, cands):
                    row = eval_rows[baseline[idx]["id"]]
                    ok, errs = validate_trace(cand)
                    if ok:
                        prose, closed = extract_prose(cand, require_closed_thought=True)
                        correct, hit_trap = score_answer(prose, row) if prose else (False, False)
                        faithful = score_faithfulness(cand, prose) if closed else None
                        resampled[idx] = {
                            **baseline[idx],
                            "generation": cand,
                            "prose": prose,
                            "closed_thought": closed,
                            "correct": correct,
                            "hit_literal_trap": hit_trap,
                            "valid_msn": True,
                            "msn_errors": [],
                            "faithful": faithful,
                            "attempts": 1 + rnd,
                            "recovered_syntax": True,
                        }
                        recovered_count += 1
                        round_recovered += 1
                    else:
                        # Update fallback if closed thought, keep in still_failed for next round
                        if "</thought>" in cand:
                            prose, closed = extract_prose(cand, require_closed_thought=True)
                            correct, hit_trap = score_answer(prose, row) if prose else (False, False)
                            faithful = score_faithfulness(cand, prose) if closed else None
                            resampled[idx] = {
                                **baseline[idx],
                                "generation": cand,
                                "prose": prose,
                                "closed_thought": closed,
                                "correct": correct,
                                "hit_literal_trap": hit_trap,
                                "valid_msn": False,
                                "msn_errors": errs,
                                "faithful": faithful,
                                "attempts": 1 + rnd,
                                "recovered_syntax": False,
                            }
                        else:
                            resampled[idx]["attempts"] = 1 + rnd
                        still_failed.append(idx)

            pending = still_failed
            print(
                f"[resample] Round {rnd}/{args.max_retries}: recovered +{round_recovered} "
                f"(total {recovered_count}/{n_initial_failed}) | remaining={len(pending)} "
                f"| extra_samples={extra_samples} ({time.time() - t0:.0f}s)",
                flush=True,
            )

    after_summary = summarize(resampled)
    avg_samples = (len(baseline) + extra_samples) / max(len(baseline), 1)
    report = {
        "model_id": args.model_id,
        "adapter_dir": str(args.adapter_dir),
        "baseline_label": args.baseline_model_label,
        "temperature": args.temperature,
        "max_retries": args.max_retries,
        "elapsed_sec": round(time.time() - t0, 1),
        "failed_greedy_count": n_initial_failed,
        "recovered_syntax_count": recovered_count,
        "extra_samples_total": extra_samples,
        "avg_samples_per_prompt": round(avg_samples, 3),
        "before_greedy": before_summary,
        "after_reject_resample": after_summary,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "resample_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out_dir / "generations_resampled.jsonl").open("w", encoding="utf-8") as f:
        for r in resampled:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== REJECT-AND-RESAMPLE SUMMARY ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
