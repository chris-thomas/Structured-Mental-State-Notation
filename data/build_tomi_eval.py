"""Build the official SymbolicToM ToMi evaluation suite (gitignored output).

Reads from the local unpacked SymbolicToM data archive (`third_party/symbolictom/extracted/SymbolicToM Datasets/`)
using Sclar et al. (ACL 2023)'s exact cleaning & sampling protocol (`utils.py` + `symbolictom.py`):
  1. Fixed and Disambiguated ToMi (`test.txt` + `test.trace`):
       100 samples per question type x 6 types = 600 items
       (50 each of first_order_{0,1}_{no_tom,tom}, second_order_{0,1}_{no_tom,tom}; 100 reality; 100 memory)
  2. Story Structure Robustness Test Sets (all questions from 100 stories each):
       - D1 (Double Room False Belief): 400 items
       - D2 (Three Active Characters):  600 items
       - D3 (Four Containers):          400 items
Total: 2,000 items written to `data/eval_tomi.jsonl` (gitignored per Sclar et al.'s data-protection request).

Usage:
  python data/build_tomi_eval.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
TOMI_BASE = ROOT / "third_party" / "symbolictom" / "extracted" / "SymbolicToM Datasets"
OUT_PATH = ROOT / "data" / "eval_tomi.jsonl"

RAW_TO_BUCKET: Dict[str, str] = {
    "first_order_0_no_tom": "tomi_1st_tb",
    "first_order_1_no_tom": "tomi_1st_tb",
    "first_order_0_tom": "tomi_1st_fb",
    "first_order_1_tom": "tomi_1st_fb",
    "second_order_0_no_tom": "tomi_2nd_tb",
    "second_order_1_no_tom": "tomi_2nd_tb",
    "second_order_0_tom": "tomi_2nd_fb",
    "second_order_1_tom": "tomi_2nd_fb",
    "reality": "tomi_reality",
    "memory": "tomi_memory",
}

RAW_TO_ORDER: Dict[str, Optional[int]] = {
    "first_order_0_no_tom": 1,
    "first_order_1_no_tom": 1,
    "first_order_0_tom": 1,
    "first_order_1_tom": 1,
    "second_order_0_no_tom": 2,
    "second_order_1_no_tom": 2,
    "second_order_0_tom": 2,
    "second_order_1_tom": 2,
    "reality": 0,
    "memory": 0,
}


def load_babi_file(txt_path: Path, trace_path: Optional[Path] = None) -> List[dict]:
    """Match SymbolicToM `utils.py:loadFileWithCleanQuestionsAndQuestionTypes` exactly."""
    traces = trace_path.read_text(encoding="utf-8").splitlines() if trace_path and trace_path.exists() else None
    items: List[dict] = []
    story_sents: List[str] = []
    q_idx = 0
    for raw_line in txt_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        if "\t" in raw_line:
            q_part, ans, _ = raw_line.strip().split("\t")
            question = q_part.split(" ", 1)[1].replace("_", " ").replace("-", " - ")
            answer = ans.replace("_", " ")
            story = " ".join(story_sents).replace("_", " ")
            qtype_raw = traces[q_idx].strip().split(",")[-2] if traces is not None else "d_set"
            items.append(
                {
                    "story": story,
                    "question": question,
                    "answer": answer,
                    "qtype_raw": qtype_raw,
                }
            )
            story_sents = []
            q_idx += 1
        else:
            sent = raw_line.strip().split(" ", 1)[1]
            if not sent.endswith("."):
                sent += "."
            story_sents.append(sent)
    return items


def make_row(row_id: str, split: str, bucket: str, qtype_raw: str, belief_order: Optional[int], item: dict) -> dict:
    prompt = f"{item['story']} {item['question']}"
    ans = item["answer"]
    return {
        "id": row_id,
        "split": split,
        "bucket": bucket,
        "qtype_raw": qtype_raw,
        "belief_order": belief_order,
        "prompt": prompt,
        "gold_answer": ans,
        "expected_keyword_groups": [[ans]],
        "literal_traps": [],
    }


def main() -> None:
    rows: List[dict] = []

    # 1. Fixed and Disambiguated ToMi (exact SymbolicToM Table 5 split: 100 per type = 600 items)
    fd_dir = TOMI_BASE / "Fixed and Unambiguous ToMi"
    fd_items = load_babi_file(fd_dir / "test.txt", fd_dir / "test.trace")
    remaining = {
        qt: 50 if "tom" in qt else 100
        for qt in RAW_TO_BUCKET
    }
    fd_count = 0
    for orig_idx, item in enumerate(fd_items):
        qt = item["qtype_raw"]
        if remaining.get(qt, 0) <= 0:
            continue
        remaining[qt] -= 1
        rows.append(
            make_row(
                row_id=f"tomi_fd_{orig_idx:04d}",
                split="fixed_disambiguated",
                bucket=RAW_TO_BUCKET[qt],
                qtype_raw=qt,
                belief_order=RAW_TO_ORDER[qt],
                item=item,
            )
        )
        fd_count += 1

    # 2. Story Structure Robustness Test Sets (D1: 400, D2: 600, D3: 400 = 1,400 items)
    ds_dir = TOMI_BASE / "Story Structure Robustness Test Sets"
    for d_name in ("D1", "D2", "D3"):
        d_items = load_babi_file(ds_dir / f"{d_name}.txt", None)
        for idx, item in enumerate(d_items):
            q = item["question"].lower()
            order = 2 if ("think that" in q or "thinks that" in q) else 1
            rows.append(
                make_row(
                    row_id=f"tomi_{d_name.lower()}_{idx:04d}",
                    split=d_name,
                    bucket=f"tomi_{d_name.lower()}",
                    qtype_raw=f"{d_name.lower()}_ord{order}",
                    belief_order=order,
                    item=item,
                )
            )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} ToMi rows -> {OUT_PATH}")
    print("Counts by bucket:")
    for bk, cnt in sorted(Counter(r["bucket"] for r in rows).items()):
        print(f"  {bk:<20}: {cnt}")


if __name__ == "__main__":
    main()
