"""Fetch and package a balanced 180-row external ToM stress-test set from real public benchmarks.

Sources (all public, ungated on Hugging Face Hub):
  1. Hi-ToM/Hi-ToM_Dataset (60 rows: orders 1-4, with distractors & deception)
  2. facebook/ExploreToM - story_structure (60 rows: 1st & 2nd-order belief questions, secret witnessing)
  3. facebook/ExploreToM - infilled_story  (60 rows: exact same 60 belief questions in naturalistic prose)

Output: data/eval_external.jsonl (schema compatible with eval_adapters.py)
"""

from __future__ import annotations

import json
import random
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fetch_hf_rows(dataset: str, offset: int, length: int, config: str = "default", split: str = "train") -> list[dict]:
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset={urllib.parse.quote(dataset)}&config={urllib.parse.quote(config)}"
        f"&split={urllib.parse.quote(split)}&offset={offset}&length={length}"
    )
    with urllib.request.urlopen(url, timeout=30) as r:
        return [item["row"] for item in json.loads(r.read().decode("utf-8"))["rows"]]


def _answer_variants(ans: str) -> list[str]:
    """Allow matching either exact underscore form (green_drawer) or spaced form (green drawer)."""
    a = ans.strip().lower()
    variants = [a]
    if "_" in a:
        variants.append(a.replace("_", " "))
    # Also accept the core noun phrase if ExploreToM has a 3-word container like 'wooden desk drawer'
    words = a.replace("_", " ").split()
    if len(words) >= 3:
        variants.append(" ".join(words[-2:]))
    return list(dict.fromkeys(variants))


def build_hitom(rng: random.Random, per_order: int = 15) -> list[dict]:
    """Fetch Hi-ToM examples across question_order 1, 2, 3, 4 (total 60 rows)."""
    by_order: dict[int, list[dict]] = {1: [], 2: [], 3: [], 4: []}
    # Hi-ToM has 1,200 rows; fetch in 100-row pages
    for offset in range(0, 1200, 100):
        batch = fetch_hf_rows("Hi-ToM/Hi-ToM_Dataset", offset=offset, length=100)
        for row in batch:
            order = int(row.get("question_order", 0))
            if order in by_order:
                by_order[order].append(row)
        if all(len(v) >= per_order * 3 for v in by_order.values()):
            break

    out: list[dict] = []
    for order in (1, 2, 3, 4):
        pool = by_order[order]
        rng.shuffle(pool)
        picked = pool[:per_order]
        for idx, row in enumerate(picked):
            story = row["story"].strip()
            q = row["question"].strip()
            ans = row["answer"].strip()
            prompt = f"{story}\n\n{q}"
            out.append(
                {
                    "id": f"hitom_ord{order}_{idx:02d}",
                    "bucket": f"hitom_order_{order}",
                    "source": "Hi-ToM/Hi-ToM_Dataset",
                    "belief_order": order,
                    "deception": bool(row.get("deception", False)),
                    "prompt": prompt,
                    "gold_answer": ans,
                    "expected_keyword_groups": [_answer_variants(ans)],
                    "literal_traps": [],
                }
            )
    return out


def build_exploretom(rng: random.Random, n_pairs: int = 60) -> list[dict]:
    """Fetch 60 real belief questions (1st & 2nd order) from facebook/ExploreToM in BOTH
    structured (`story_structure`) and naturalistic (`infilled_story`) prose."""
    candidates_1st: list[dict] = []
    candidates_2nd: list[dict] = []
    seen_q = set()

    for offset in range(0, 1500, 100):
        batch = fetch_hf_rows("facebook/ExploreToM", offset=offset, length=100)
        for row in batch:
            order = row.get("qprop=nth_order")
            ans = (row.get("expected_answer") or "").strip()
            q = (row.get("question") or "").strip()
            s_struct = (row.get("story_structure") or "").strip()
            s_prose = (row.get("infilled_story") or "").strip()
            if not ans or not q or not s_struct or not s_prose:
                continue
            # Filter out binary yes/no or overly long stories (>2200 chars) so prompts fit comfortably
            if ans.lower() in ("yes", "no", "true", "false") or len(s_prose) > 2200:
                continue
            key = (s_struct[:120], q)
            if key in seen_q:
                continue
            seen_q.add(key)
            if order == 1:
                candidates_1st.append(row)
            elif order == 2:
                candidates_2nd.append(row)
        if len(candidates_1st) >= n_pairs and len(candidates_2nd) >= n_pairs:
            break

    rng.shuffle(candidates_1st)
    rng.shuffle(candidates_2nd)
    half = n_pairs // 2
    picked = [(1, r) for r in candidates_1st[:half]] + [(2, r) for r in candidates_2nd[: n_pairs - half]]
    rng.shuffle(picked)

    out: list[dict] = []
    for idx, (order, row) in enumerate(picked):
        ans = row["expected_answer"].strip()
        q = row["question"].strip()
        variants = _answer_variants(ans)
        out.append(
            {
                "id": f"exploretom_struct_{idx:02d}",
                "bucket": "exploretom_structured",
                "source": "facebook/ExploreToM",
                "belief_order": order,
                "prompt": f"{row['story_structure'].strip()} {q}",
                "gold_answer": ans,
                "expected_keyword_groups": [variants],
                "literal_traps": [],
            }
        )
        out.append(
            {
                "id": f"exploretom_prose_{idx:02d}",
                "bucket": "exploretom_naturalistic",
                "source": "facebook/ExploreToM",
                "belief_order": order,
                "prompt": f"{row['infilled_story'].strip()}\n\n{q}",
                "gold_answer": ans,
                "expected_keyword_groups": [variants],
                "literal_traps": [],
            }
        )
    return out


def main() -> None:
    rng = random.Random(2026)
    hitom = build_hitom(rng, per_order=15)
    explore = build_exploretom(rng, n_pairs=60)
    rows = hitom + explore

    out_path = ROOT / "data" / "eval_external.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    counts = Counter(r["bucket"] for r in rows)
    print(f"Wrote {len(rows)} external eval rows -> {out_path}")
    for b, c in sorted(counts.items()):
        print(f"  {b:26s}: {c}")
    print("\nSample Hi-ToM order 4:", next(r for r in hitom if r["belief_order"] == 4)["prompt"][:320], "...")
    print("\nSample ExploreToM naturalistic:", next(r for r in explore if r["bucket"] == "exploretom_naturalistic")["prompt"][:320], "...")


if __name__ == "__main__":
    main()
