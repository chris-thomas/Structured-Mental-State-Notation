"""Build a 1:1 general-instruction replay mix for the ULMFiT/anti-forgetting SFT ablation.

Combines:
  - 1,400 MSN-Lite v3 training rows (`data/exp_msn_v3.jsonl`)
  - 1,400 general instruction-following rows sampled from `yahma/alpaca-cleaned` (seed=42)

Writes `data/exp_msn_v3_replay.jsonl` (2,800 rows, shuffled seed=42) in the exact
`{"prompt": ..., "completion": ...}` format expected by `train_sft.py`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    msn_path = ROOT / "data" / "exp_msn_v3.jsonl"
    out_path = ROOT / "data" / "exp_msn_v3_replay.jsonl"

    msn_rows = [json.loads(l) for l in msn_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n_msn = len(msn_rows)
    print(f"Loaded {n_msn} MSN-Lite v3 rows from {msn_path}")

    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    candidates = []
    for row in ds:
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        if not instr or not out:
            continue
        prompt = f"{instr}\n\n{inp}" if inp else instr
        # Keep concise, clean examples well within max_seq_len=1024 and avoid <thought> collisions
        if len(prompt) + len(out) > 2200 or "<thought>" in prompt or "<thought>" in out:
            continue
        candidates.append({"prompt": prompt, "completion": out})

    rng = random.Random(42)
    rng.shuffle(candidates)
    replay_rows = candidates[:n_msn]
    print(f"Sampled {len(replay_rows)} general instruction replay rows from yahma/alpaca-cleaned (pool={len(candidates)})")

    combined = msn_rows + replay_rows
    rng.shuffle(combined)
    with out_path.open("w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(combined)} combined rows -> {out_path}")


if __name__ == "__main__":
    main()
