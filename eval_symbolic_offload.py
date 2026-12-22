"""Zero-GPU Symbolic Offload & Error-Decomposition Audit.

Replays every saved MSN-Lite model trace (`generations.jsonl`) across all three locked
benchmarks through our deterministic symbolic belief executor (`schema/execute_msn.py`):
  1. Internal Eval (`data/eval.jsonl`, 140 ToM rows: 70 ID 2nd/3rd + 70 OOD 4th/5th)
  2. Public External (`data/eval_external.jsonl`, 180 rows: 60 Hi-ToM + 60 ExploreToM Struct + 60 Prose)
  3. Fresh Official ExploreToM (`data/eval_exploretom_fresh.jsonl`, 120 rows: 60 Struct + 60 Prose)

Decomposes every prediction into 4 mutually exclusive outcomes:
  - both_right           : Neural DERIVE/prose right AND Symbolic executor right
  - reasoning_recovered  : Neural WRONG, Symbolic executor RIGHT (pure bookkeeping/recursion error)
  - grounding_error      : Neural WRONG AND Symbolic executor WRONG/unparseable (semantic parsing error)
  - neural_only_right    : Neural RIGHT, Symbolic executor WRONG/unparseable (bypass / unfaithful / syntax quirk)

Usage:
  .venv\\Scripts\\python.exe eval_symbolic_offload.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eval_adapters import score_answer  # noqa: E402
from schema.execute_msn import execute_trace  # noqa: E402


BENCHMARK_FILES = {
    "internal": ROOT / "data" / "eval.jsonl",
    "external": ROOT / "data" / "eval_external.jsonl",
    "fresh": ROOT / "data" / "eval_exploretom_fresh.jsonl",
}

# (benchmark, display_name, generations_path, model_key)
TARGETS: List[Tuple[str, str, str, str]] = [
    # --- Internal 140 ToM rows (excludes 70 figurative rows) ---
    ("internal", "Gemma4 Base v2 MSN", "outputs/eval/generations.jsonl", "msn"),
    ("internal", "Gemma4 Base v3 QLoRA", "outputs/eval_v3/generations.jsonl", "msn_v3_qlora"),
    ("internal", "Gemma4 Base v3 QDoRA", "outputs/eval_v3/generations.jsonl", "msn_v3_qdora"),
    ("internal", "Gemma4 -it v3 SFT", "outputs/eval_it_sft/generations.jsonl", "it_msn_v3_qlora"),
    ("internal", "Gemma4 -it v4 SFT", "outputs/eval_v4_sft/generations.jsonl", "it_msn_v4_sft"),
    ("internal", "Gemma4 -it v4 GRPO", "outputs/eval_v4_grpo/generations.jsonl", "it_msn_v4_grpo"),
    ("internal", "Qwen3.5-4B v3 SFT", "outputs/eval_qwen35_internal/generations.jsonl", "qwen35_msn_v3"),
    # --- Public External 180 rows (60 Hi-ToM + 60 ExploreToM Struct + 60 Prose) ---
    ("external", "Gemma4 Base v3 QLoRA", "outputs/eval_external/generations.jsonl", "msn_v3_qlora"),
    ("external", "Gemma4 -it v3 SFT", "outputs/eval_it_external_sft/generations.jsonl", "it_msn_v3_qlora"),
    ("external", "Gemma4 -it v4 SFT", "outputs/eval_v4_external_sft/generations.jsonl", "it_msn_v4_sft"),
    ("external", "Gemma4 -it v4 GRPO", "outputs/eval_v4_external_grpo/generations.jsonl", "it_msn_v4_grpo"),
    ("external", "Qwen3.5-4B v3 SFT", "outputs/eval_qwen35_external/generations.jsonl", "qwen35_msn_v3"),
    # --- Fresh Official ExploreToM 120 rows (60 Struct + 60 Prose) ---
    ("fresh", "Gemma4 -it v3 SFT", "outputs/eval_fresh_exploretom_it/generations.jsonl", "it_msn_v3_qlora"),
    ("fresh", "Gemma4 -it v4 SFT", "outputs/eval_fresh_exploretom_it/generations.jsonl", "it_msn_v4_sft"),
    ("fresh", "Gemma4 -it v4 GRPO", "outputs/eval_fresh_exploretom_it/generations.jsonl", "it_msn_v4_grpo"),
    ("fresh", "Qwen3.5-4B v3 SFT", "outputs/eval_qwen35_fresh_exploretom/generations.jsonl", "qwen35_msn_v3"),
]


def load_eval_index(path: Path) -> Dict[str, dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["id"]: r for r in rows}


def score_exec_pred(pred: Optional[str], eval_row: dict) -> Tuple[bool, bool]:
    """Return (exact_match, space_norm_match) using eval_adapters.score_answer."""
    if not pred:
        return False, False
    exact_ok, _ = score_answer(pred, eval_row)
    norm_pred = pred.replace("_", " ")
    norm_ok, _ = score_answer(norm_pred, eval_row)
    return exact_ok, norm_ok


def bucket_group(bench: str, bucket: str) -> str:
    if bench == "external" and bucket.startswith("hitom_"):
        return "hitom_all"
    return bucket


def audit_target(bench: str, display: str, gen_path: Path, model_key: str, eval_idx: Dict[str, dict]) -> dict:
    rows = [
        json.loads(l)
        for l in gen_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    rows = [r for r in rows if r.get("model") == model_key and r.get("bucket") != "figurative"]

    overall = defaultdict(int)
    by_bucket: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    examples = {"reasoning_recovered": [], "grounding_error": [], "neural_only_right": []}

    for r in rows:
        ev = eval_idx[r["id"]]
        neural_ok = bool(r["correct"])
        pred, dbg = execute_trace(r["generation"])
        parsed = bool(dbg.get("parsed")) and pred is not None
        exec_exact, exec_ok = score_exec_pred(pred, ev)

        b_key = bucket_group(bench, r["bucket"])
        for d in (overall, by_bucket[b_key]):
            d["total"] += 1
            d["neural_correct"] += int(neural_ok)
            d["exec_parsed"] += int(parsed)
            d["exec_exact_correct"] += int(exec_exact)
            d["exec_correct"] += int(exec_ok)
            if neural_ok and exec_ok:
                d["both_right"] += 1
            elif (not neural_ok) and exec_ok:
                d["reasoning_recovered"] += 1
            elif (not neural_ok) and (not exec_ok):
                d["grounding_error"] += 1
                if not parsed:
                    d["grounding_parse_fail"] += 1
                else:
                    d["grounding_wrong_world"] += 1
            else:
                d["neural_only_right"] += 1
                if not parsed:
                    d["neural_only_parse_fail"] += 1
                else:
                    d["neural_only_exec_mismatch"] += 1

        # Keep up to 3 illustrative examples per error category
        sample = {
            "id": r["id"],
            "bucket": r["bucket"],
            "gold": r["gold_answer"],
            "exec_pred": pred,
            "parsed": parsed,
            "dbg": {k: v for k, v in dbg.items() if k != "world_loc"},
            "generation_head": r["generation"][:700],
        }
        if (not neural_ok) and exec_ok and len(examples["reasoning_recovered"]) < 3:
            examples["reasoning_recovered"].append(sample)
        elif (not neural_ok) and (not exec_ok) and parsed and len(examples["grounding_error"]) < 3:
            examples["grounding_error"].append(sample)
        elif neural_ok and (not exec_ok) and len(examples["neural_only_right"]) < 3:
            examples["neural_only_right"].append(sample)

    def finalize(d: Dict[str, int]) -> dict:
        n = max(1, d["total"])
        neural_err = d["total"] - d["neural_correct"]
        keys = [
            "total", "neural_correct", "exec_parsed", "exec_exact_correct", "exec_correct",
            "both_right", "reasoning_recovered", "grounding_error",
            "grounding_parse_fail", "grounding_wrong_world",
            "neural_only_right", "neural_only_parse_fail", "neural_only_exec_mismatch",
        ]
        base = {k: d.get(k, 0) for k in keys}
        return {
            **base,
            "neural_acc": round(100.0 * base["neural_correct"] / n, 1),
            "exec_acc": round(100.0 * base["exec_correct"] / n, 1),
            "exec_exact_acc": round(100.0 * base["exec_exact_correct"] / n, 1),
            "exec_parse_rate": round(100.0 * base["exec_parsed"] / n, 1),
            "delta_pts": round(100.0 * (base["exec_correct"] - base["neural_correct"]) / n, 1),
            "hybrid_fallback_acc": round(
                100.0 * (base["exec_correct"] + base["neural_only_parse_fail"]) / n, 1
            ),
            "share_errors_reasoning": round(100.0 * base["reasoning_recovered"] / neural_err, 1) if neural_err else 0.0,
            "share_errors_grounding": round(100.0 * base["grounding_error"] / neural_err, 1) if neural_err else 0.0,
        }

    return {
        "benchmark": bench,
        "model": display,
        "overall": finalize(overall),
        "by_bucket": {k: finalize(v) for k, v in sorted(by_bucket.items())},
        "examples": examples,
    }


def main() -> None:
    eval_indices = {k: load_eval_index(p) for k, p in BENCHMARK_FILES.items()}
    results = []
    for bench, display, rel_path, model_key in TARGETS:
        p = ROOT / rel_path
        if not p.exists():
            print(f"[skip] missing {p}")
            continue
        res = audit_target(bench, display, p, model_key, eval_indices[bench])
        results.append(res)

    out_dir = ROOT / "outputs" / "symbolic_offload_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "report.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Pretty-print concise summary tables per benchmark
    for bench, title in [
        ("internal", "INTERNAL EVAL (140 ToM rows: 70 ID 2nd/3rd + 70 OOD 4th/5th)"),
        ("external", "PUBLIC EXTERNAL (180 rows: 60 Hi-ToM + 60 ExploreToM Struct + 60 Prose)"),
        ("fresh", "FRESH OFFICIAL EXPLORETOM (120 rows: 60 Struct + 60 335-word Prose)"),
    ]:
        print("\n" + "=" * 112)
        print(title)
        print("=" * 112)
        hdr = (
            f"{'Model':<24} | {'Neural':>6} | {'SymExec':>7} | {'Delta':>6} | {'Parse%':>6} | "
            f"{'Recov(R)':>8} | {'Ground(G)':>9} | {'NeurOnly':>8} | {'Err=G%':>6}"
        )
        print(hdr)
        print("-" * 112)
        for r in [x for x in results if x["benchmark"] == bench]:
            o = r["overall"]
            print(
                f"{r['model']:<24} | {o['neural_acc']:5.1f}% | {o['exec_acc']:6.1f}% | "
                f"{o['delta_pts']:+5.1f} | {o['exec_parse_rate']:5.1f}% | "
                f"{o['reasoning_recovered']:8d} | {o['grounding_error']:9d} | "
                f"{o['neural_only_right']:8d} | {o['share_errors_grounding']:5.1f}%"
            )
            for bk, bo in r["by_bucket"].items():
                print(
                    f"   └─ {bk:<19} | {bo['neural_acc']:5.1f}% | {bo['exec_acc']:6.1f}% | "
                    f"{bo['delta_pts']:+5.1f} | {bo['exec_parse_rate']:5.1f}% | "
                    f"{bo['reasoning_recovered']:8d} | {bo['grounding_error']:9d} | "
                    f"{bo['neural_only_right']:8d} | {bo['share_errors_grounding']:5.1f}%"
                )

    print(f"\nSaved full JSON report -> {out_path}")


if __name__ == "__main__":
    main()
