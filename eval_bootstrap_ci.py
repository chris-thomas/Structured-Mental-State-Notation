"""Zero-GPU paired bootstrap 95% confidence intervals and McNemar exact tests
from saved generations.jsonl files (10,000 resamples, fixed seed=42).

Outputs `outputs/bootstrap_ci/report.json` and prints a concise summary table
identifying which headline gaps are statistically clear vs. within sampling noise.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs" / "bootstrap_ci"


def load_binary(
    path: Path,
    model_filter: Optional[str] = None,
    bucket_filter: Optional[Sequence[str]] = None,
    order_filter: Optional[Sequence[int]] = None,
    score_key: str = "correct",
    head_noun_fallback: bool = False,
) -> Dict[str, int]:
    out: Dict[str, int] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if model_filter is not None and r.get("model") != model_filter:
                continue
            if bucket_filter is not None and r.get("bucket") not in bucket_filter:
                continue
            if order_filter is not None and r.get("belief_order") not in order_filter:
                continue
            val = r.get(score_key)
            if head_noun_fallback and score_key == "head_noun_ok":
                gold = (r.get("gold_answer") or "").lower().strip()
                prose = (r.get("prose") or "").lower()
                head = gold.split()[-1] if gold else ""
                val = bool(r.get("correct")) or (bool(r.get("closed_thought", True)) and bool(head) and head in prose)
            out[r["id"]] = 1 if val else 0
    return out


def load_valid_vs_broken(
    path: Path,
    model_filter: Optional[str] = None,
    bucket_filter: Optional[Sequence[str]] = None,
    head_noun: bool = False,
) -> Tuple[List[int], List[int]]:
    valid_scores: List[int] = []
    broken_scores: List[int] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if model_filter is not None and r.get("model") != model_filter:
                continue
            if bucket_filter is not None and r.get("bucket") not in bucket_filter:
                continue
            if head_noun:
                gold = (r.get("gold_answer") or "").lower().strip()
                prose = (r.get("prose") or "").lower()
                head = gold.split()[-1] if gold else ""
                sc = 1 if (bool(r.get("correct")) or (bool(r.get("closed_thought", True)) and bool(head) and head in prose)) else 0
            else:
                sc = 1 if r.get("correct") else 0
            if r.get("valid_msn"):
                valid_scores.append(sc)
            else:
                broken_scores.append(sc)
    return valid_scores, broken_scores


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap(
    a: Dict[str, int],
    b: Dict[str, int],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    ids = sorted(set(a.keys()) & set(b.keys()))
    n = len(ids)
    assert n > 0, "No overlapping IDs!"
    va = [a[i] for i in ids]
    vb = [b[i] for i in ids]
    acc_a = 100.0 * sum(va) / n
    acc_b = 100.0 * sum(vb) / n
    diff = acc_b - acc_a

    # Discordant pairs: b_wins (0->1), a_wins (1->0)
    b_wins = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
    a_wins = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
    p_mcnemar = exact_mcnemar_p(b_wins, a_wins)

    rng = random.Random(seed)
    diffs: List[float] = []
    boot_a: List[float] = []
    boot_b: List[float] = []
    for _ in range(n_boot):
        sa = 0
        sb = 0
        for _ in range(n):
            idx = rng.randrange(n)
            sa += va[idx]
            sb += vb[idx]
        pa = 100.0 * sa / n
        pb = 100.0 * sb / n
        boot_a.append(pa)
        boot_b.append(pb)
        diffs.append(pb - pa)
    diffs.sort()
    boot_a.sort()
    boot_b.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = int(0.975 * n_boot)
    return {
        "n": n,
        "acc_a": round(acc_a, 1),
        "ci_a": [round(boot_a[lo_idx], 1), round(boot_a[hi_idx], 1)],
        "acc_b": round(acc_b, 1),
        "ci_b": [round(boot_b[lo_idx], 1), round(boot_b[hi_idx], 1)],
        "diff_b_minus_a": round(diff, 1),
        "ci_diff": [round(diffs[lo_idx], 1), round(diffs[hi_idx], 1)],
        "crosses_zero": diffs[lo_idx] <= 0.0 <= diffs[hi_idx],
        "b_wins": b_wins,
        "a_wins": a_wins,
        "mcnemar_p": round(p_mcnemar, 5),
    }


def unpaired_bootstrap(
    v_valid: List[int],
    v_broken: List[int],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    nv, nb = len(v_valid), len(v_broken)
    pv = 100.0 * sum(v_valid) / nv
    pb = 100.0 * sum(v_broken) / nb
    gap = pv - pb
    rng = random.Random(seed)
    gaps: List[float] = []
    for _ in range(n_boot):
        sv = sum(v_valid[rng.randrange(nv)] for _ in range(nv))
        sb = sum(v_broken[rng.randrange(nb)] for _ in range(nb))
        gaps.append(100.0 * sv / nv - 100.0 * sb / nb)
    gaps.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = int(0.975 * n_boot)
    return {
        "n_valid": nv,
        "n_broken": nb,
        "acc_valid": round(pv, 1),
        "acc_broken": round(pb, 1),
        "gap": round(gap, 1),
        "ci_gap": [round(gaps[lo_idx], 1), round(gaps[hi_idx], 1)],
        "crosses_zero": gaps[lo_idx] <= 0.0 <= gaps[hi_idx],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    O = ROOT / "outputs"

    HITOM = ["hitom_order_1", "hitom_order_2", "hitom_order_3", "hitom_order_4"]
    EXT_ALL = HITOM + ["exploretom_structured", "exploretom_naturalistic"]

    paired_tests = [
        # Finding 1: Format & RLVR
        (
            "F1: v2 vs v3 (Gemma Base, OOD 5th-order, n=35)",
            load_binary(O / "eval/generations.jsonl", "msn", order_filter=[5]),
            load_binary(O / "eval_v3/generations.jsonl", "msn_v3_qlora", order_filter=[5]),
        ),
        (
            "F1: v3 QLoRA vs QDoRA (Gemma Base, OOD 5th-order, n=35)",
            load_binary(O / "eval_v3/generations.jsonl", "msn_v3_qlora", order_filter=[5]),
            load_binary(O / "eval_v3/generations.jsonl", "msn_v3_qdora", order_filter=[5]),
        ),
        (
            "F1: v3 QLoRA vs QDoRA (Gemma Base, Metaphors, n=70)",
            load_binary(O / "eval_v3/generations.jsonl", "msn_v3_qlora", bucket_filter=["figurative"]),
            load_binary(O / "eval_v3/generations.jsonl", "msn_v3_qdora", bucket_filter=["figurative"]),
        ),
        (
            "F1: v4 SFT vs v4 GRPO (Gemma -it, OOD 4th-order, n=35)",
            load_binary(O / "eval_v4_sft/generations.jsonl", "it_msn_v4_sft", order_filter=[4]),
            load_binary(O / "eval_v4_grpo/generations.jsonl", "it_msn_v4_grpo", order_filter=[4]),
        ),
        (
            "F1: v4 SFT vs v4 GRPO (Gemma -it, Internal All, n=210)",
            load_binary(O / "eval_v4_sft/generations.jsonl", "it_msn_v4_sft"),
            load_binary(O / "eval_v4_grpo/generations.jsonl", "it_msn_v4_grpo"),
        ),
        # Finding 2: Resampling & Matched Controls
        (
            "F2: Gemma -it English CoT (ep3) vs -it v3+Resample (Hi-ToM, n=60)",
            load_binary(O / "eval_it_control_external/generations.jsonl", "it_control_ep3", bucket_filter=HITOM),
            load_binary(O / "resample_it_v3/generations_resampled.jsonl", bucket_filter=HITOM),
        ),
        (
            "F2: Gemma -it English CoT (ep1) vs -it v3+Resample (Hi-ToM, n=60)",
            load_binary(O / "eval_it_control_external/generations.jsonl", "it_control_ep1", bucket_filter=HITOM),
            load_binary(O / "resample_it_v3/generations_resampled.jsonl", bucket_filter=HITOM),
        ),
        (
            "F2: Gemma -it English CoT (ep3) vs -it v3 (Public External, n=180)",
            load_binary(O / "eval_it_control_external/generations.jsonl", "it_control_ep3"),
            load_binary(O / "eval_it_external_sft/generations.jsonl", "it_msn_v3_qlora"),
        ),
        (
            "F2: Gemma -it English CoT (ep3) vs -it v3 (Fresh ExploreToM, n=120)",
            load_binary(O / "eval_it_control_fresh/generations.jsonl", "it_control_ep3"),
            load_binary(O / "eval_fresh_exploretom_it/generations.jsonl", "it_msn_v3_qlora"),
        ),
        (
            "F2: Qwen3.5 v3 greedy vs v3+Resample (Public External, n=180)",
            load_binary(O / "eval_qwen35_external/generations.jsonl", "qwen35_msn_v3"),
            load_binary(O / "resample_qwen35_v3/generations_resampled.jsonl"),
        ),
        (
            "F2: Qwen3.5 English CoT vs Qwen3.5 v3+Resample (Public External, n=180)",
            load_binary(O / "eval_qwen35_external/generations.jsonl", "qwen35_control"),
            load_binary(O / "resample_qwen35_v3/generations_resampled.jsonl"),
        ),
        (
            "F2: Gemma -it Zero-Shot vs -it English CoT ep1 (Fresh ET, n=120)",
            load_binary(O / "eval_fresh_exploretom_it/generations.jsonl", "base"),
            load_binary(O / "eval_it_control_fresh/generations.jsonl", "it_control_ep1"),
        ),
        # Finding 3: Symbolic Offload (v5 -> v5.1)
        (
            "F3: Gemma -it Zero-Shot vs v5.1 (Public External, n=180)",
            load_binary(O / "eval_it_external_zeroshot/generations.jsonl", "base"),
            load_binary(O / "eval_v5_1_neurosymbolic/gemma4_it/generations.jsonl", bucket_filter=EXT_ALL, score_key="final_exact_ok"),
        ),
        (
            "F3: Gemma -it v5 vs v5.1 (Public External, n=180)",
            load_binary(O / "eval_v5_neurosymbolic/gemma4_it/generations.jsonl", bucket_filter=EXT_ALL, score_key="final_exact_ok"),
            load_binary(O / "eval_v5_1_neurosymbolic/gemma4_it/generations.jsonl", bucket_filter=EXT_ALL, score_key="final_exact_ok"),
        ),
        (
            "F3: Gemma -it v5 vs v5.1 (Fresh Prose #1, n=60)",
            load_binary(O / "eval_v5_neurosymbolic/gemma4_it/generations.jsonl", bucket_filter=["exploretom_fresh_naturalistic"], score_key="final_exact_ok"),
            load_binary(O / "eval_v5_1_neurosymbolic/gemma4_it/generations.jsonl", bucket_filter=["exploretom_fresh_naturalistic"], score_key="final_exact_ok"),
        ),
        (
            "F3: Qwen3.5 v5 vs v5.1 (Public External, n=180)",
            load_binary(O / "eval_v5_neurosymbolic/qwen35_4b/generations.jsonl", bucket_filter=EXT_ALL, score_key="final_exact_ok"),
            load_binary(O / "eval_v5_1_neurosymbolic/qwen35_4b/generations.jsonl", bucket_filter=EXT_ALL, score_key="final_exact_ok"),
        ),
        (
            "F3: Qwen3.5 v5 vs v5.1 (Fresh Prose #1, n=60)",
            load_binary(O / "eval_v5_neurosymbolic/qwen35_4b/generations.jsonl", bucket_filter=["exploretom_fresh_naturalistic"], score_key="final_exact_ok"),
            load_binary(O / "eval_v5_1_neurosymbolic/qwen35_4b/generations.jsonl", bucket_filter=["exploretom_fresh_naturalistic"], score_key="final_exact_ok"),
        ),
        (
            "F3: Gemma -it Zero-Shot vs v5.1 (Fresh Prose #1, n=60)",
            load_binary(O / "eval_fresh_exploretom_it/generations.jsonl", "base", bucket_filter=["exploretom_fresh_naturalistic"]),
            load_binary(O / "eval_v5_1_neurosymbolic/gemma4_it/generations.jsonl", bucket_filter=["exploretom_fresh_naturalistic"], score_key="final_exact_ok"),
        ),
        # Blind Holdout #2 (strictly untouched)
        (
            "H2: Gemma -it v5 vs v5.1 (Blind Holdout #2 Prose, n=60)",
            load_binary(O / "eval_holdout2/v5_gemma4_it/generations.jsonl", bucket_filter=["exploretom_holdout2_naturalistic"], score_key="final_exact_ok"),
            load_binary(O / "eval_holdout2/v5_1_gemma4_it/generations.jsonl", bucket_filter=["exploretom_holdout2_naturalistic"], score_key="final_exact_ok"),
        ),
        (
            "H2: Qwen3.5 v5 vs v5.1 (Blind Holdout #2 Prose, n=60)",
            load_binary(O / "eval_holdout2/v5_qwen35_4b/generations.jsonl", bucket_filter=["exploretom_holdout2_naturalistic"], score_key="final_exact_ok"),
            load_binary(O / "eval_holdout2/v5_1_qwen35_4b/generations.jsonl", bucket_filter=["exploretom_holdout2_naturalistic"], score_key="final_exact_ok"),
        ),
        (
            "H2: Gemma -it Zero-Shot vs v5.1 (Blind Holdout #2 Prose, n=60)",
            load_binary(O / "eval_holdout2/zeroshot_gemma4_it/generations.jsonl", "base", bucket_filter=["exploretom_holdout2_naturalistic"]),
            load_binary(O / "eval_holdout2/v5_1_gemma4_it/generations.jsonl", bucket_filter=["exploretom_holdout2_naturalistic"], score_key="final_exact_ok"),
        ),
        (
            "H2: Qwen3.5 Zero-Shot vs v5.1 (Blind Holdout #2 Prose, n=60)",
            load_binary(O / "eval_holdout2/zeroshot_qwen35_4b/generations.jsonl", "base", bucket_filter=["exploretom_holdout2_naturalistic"]),
            load_binary(O / "eval_holdout2/v5_1_qwen35_4b/generations.jsonl", bucket_filter=["exploretom_holdout2_naturalistic"], score_key="final_exact_ok"),
        ),
        # Pooled Fresh Prose (Fresh #1 + Blind Holdout #2, n=120)
        (
            "Pooled: Gemma -it v5 vs v5.1 (All Fresh Prose, n=120)",
            {
                **load_binary(O / "eval_v5_neurosymbolic/gemma4_it/generations.jsonl", bucket_filter=["exploretom_fresh_naturalistic"], score_key="final_exact_ok"),
                **load_binary(O / "eval_holdout2/v5_gemma4_it/generations.jsonl", bucket_filter=["exploretom_holdout2_naturalistic"], score_key="final_exact_ok"),
            },
            {
                **load_binary(O / "eval_v5_1_neurosymbolic/gemma4_it/generations.jsonl", bucket_filter=["exploretom_fresh_naturalistic"], score_key="final_exact_ok"),
                **load_binary(O / "eval_holdout2/v5_1_gemma4_it/generations.jsonl", bucket_filter=["exploretom_holdout2_naturalistic"], score_key="final_exact_ok"),
            },
        ),
        (
            "Pooled: Qwen3.5 v5 vs v5.1 (All Fresh Prose, n=120)",
            {
                **load_binary(O / "eval_v5_neurosymbolic/qwen35_4b/generations.jsonl", bucket_filter=["exploretom_fresh_naturalistic"], score_key="final_exact_ok"),
                **load_binary(O / "eval_holdout2/v5_qwen35_4b/generations.jsonl", bucket_filter=["exploretom_holdout2_naturalistic"], score_key="final_exact_ok"),
            },
            {
                **load_binary(O / "eval_v5_1_neurosymbolic/qwen35_4b/generations.jsonl", bucket_filter=["exploretom_fresh_naturalistic"], score_key="final_exact_ok"),
                **load_binary(O / "eval_holdout2/v5_1_qwen35_4b/generations.jsonl", bucket_filter=["exploretom_holdout2_naturalistic"], score_key="final_exact_ok"),
            },
        ),
        # Replay anti-forgetting SFT ablation
        (
            "Replay: Gemma -it Zero-Shot vs Replay Ep1 (Fresh ET #1, n=120)",
            load_binary(O / "eval_fresh_exploretom_it/generations.jsonl", "base"),
            load_binary(O / "eval_it_replay_fresh/generations.jsonl", "it_msn_v3_replay_ep1"),
        ),
        (
            "Replay: Gemma -it Zero-Shot vs Replay Ep2 (Blind Holdout #2, n=120)",
            load_binary(O / "eval_holdout2/zeroshot_gemma4_it/generations.jsonl", "base"),
            load_binary(O / "eval_it_replay_holdout2/generations.jsonl", "it_msn_v3_replay_ep2"),
        ),
    ]

    unpaired_tests = [
        (
            "Signal: Gemma Base v3, ET prose (head-noun, n=60)",
            *load_valid_vs_broken(O / "eval_external/generations.jsonl", "msn_v3_qlora", bucket_filter=["exploretom_naturalistic"], head_noun=True),
        ),
        (
            "Signal: Gemma -it v3, Public External (n=180)",
            *load_valid_vs_broken(O / "eval_it_external_sft/generations.jsonl", "it_msn_v3_qlora"),
        ),
        (
            "Signal: Gemma -it v4 GRPO + Resample, Public External (n=180)",
            *load_valid_vs_broken(O / "resample_v4_grpo/generations_resampled.jsonl"),
        ),
        (
            "Signal: Qwen3.5 v3, Public External (n=180)",
            *load_valid_vs_broken(O / "eval_qwen35_external/generations.jsonl", "qwen35_msn_v3"),
        ),
        (
            "Signal: Qwen3.5 v3, Fresh ExploreToM (n=120)",
            *load_valid_vs_broken(O / "eval_qwen35_fresh_exploretom/generations.jsonl", "qwen35_msn_v3"),
        ),
    ]

    results = {"paired": {}, "unpaired_syntax_signal": {}}
    print("=== PAIRED BOOTSTRAP 95% CIs (10,000 resamples, seed=42) ===")
    for name, a, b in paired_tests:
        res = paired_bootstrap(a, b)
        results["paired"][name] = res
        flag = "CROSSES 0 (NOISE)" if res["crosses_zero"] else "CLEAR"
        print(
            f"{name:68} | {res['acc_a']:5.1f}% -> {res['acc_b']:5.1f}% | "
            f"diff={res['diff_b_minus_a']:+5.1f} [{res['ci_diff'][0]:+5.1f}, {res['ci_diff'][1]:+5.1f}] | "
            f"McNemar p={res['mcnemar_p']:.4f} | {flag}"
        )

    print("\n=== UNPAIRED BOOTSTRAP 95% CIs FOR SYNTAX SIGNAL (VALID vs BROKEN) ===")
    for name, vv, vb in unpaired_tests:
        res = unpaired_bootstrap(vv, vb)
        results["unpaired_syntax_signal"][name] = res
        flag = "CROSSES 0" if res["crosses_zero"] else "CLEAR"
        print(
            f"{name:62} | V={res['acc_valid']:5.1f}% (n={res['n_valid']:3}) vs B={res['acc_broken']:5.1f}% (n={res['n_broken']:2}) | "
            f"gap={res['gap']:+5.1f} [{res['ci_gap'][0]:+5.1f}, {res['ci_gap'][1]:+5.1f}] | {flag}"
        )

    out_path = OUT_DIR / "report.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
