"""Build the 2x2 factorial ablation datasets isolating v3's two changes:
  Factor A: Nested brackets `BEL(A, BEL(B))` vs. Flat paths `BEL[A > B]`
  Factor B: No English anchor vs. One-line English anchor (`A thinks ... -> loc(...)`)

Existing datasets:
  - data/exp_msn.jsonl            : Nested brackets + No anchor  (v2)
  - data/exp_msn_v3.jsonl         : Flat paths      + With anchor (v3)

New datasets generated here (exact same 1,400 SHA-256-matched prompts):
  - data/exp_msn_v3_flat_only.jsonl : Flat paths      + No anchor   (v3a)
  - data/exp_msn_v2_anchor.jsonl    : Nested brackets + With anchor (v2a)

Usage:
  python data/build_v3_factorial.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from schema.validate_msn import validate_trace  # noqa: E402

V2_PATH = ROOT / "data" / "exp_msn.jsonl"
V3_PATH = ROOT / "data" / "exp_msn_v3.jsonl"
OUT_FLAT_ONLY = ROOT / "data" / "exp_msn_v3_flat_only.jsonl"
OUT_V2_ANCHOR = ROOT / "data" / "exp_msn_v2_anchor.jsonl"

ANCHOR_RE = re.compile(r"^(\s+)(?:[^\n]+?)\s+->\s+(loc\(.+)$")
FLAT_BEL_RE = re.compile(r"BEL\[([^\]]+)\]")


def flat_to_nested(text: str) -> str:
    def _repl(m: re.Match) -> str:
        agents = [a.strip() for a in m.group(1).split(">")]
        out = f"BEL({agents[-1]})"
        for a in reversed(agents[:-1]):
            out = f"BEL({a}, {out})"
        return out

    return FLAT_BEL_RE.sub(_repl, text)


def strip_anchors(text: str) -> str:
    out_lines = []
    for line in text.splitlines():
        m = ANCHOR_RE.match(line)
        if m:
            out_lines.append(f"{m.group(1)}{m.group(2)}")
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def main() -> None:
    v2_rows = [json.loads(l) for l in V2_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    v3_rows = [json.loads(l) for l in V3_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(v2_rows) == len(v3_rows) == 1400
    assert all(a["prompt"] == b["prompt"] for a, b in zip(v2_rows, v3_rows))

    flat_only_rows = []
    v2_anchor_rows = []
    roundtrip_exact = 0
    for r2, r3 in zip(v2_rows, v3_rows):
        c3 = r3["completion"]
        c_flat_only = strip_anchors(c3)
        c_v2_anchor = flat_to_nested(c3)

        # Verify exact 2x2 algebraic consistency: flat_to_nested(strip_anchors(v3)) == v2!
        if flat_to_nested(c_flat_only) == r2["completion"]:
            roundtrip_exact += 1
        else:
            raise AssertionError(f"Round-trip mismatch on id={r3.get('id')}\nV2:\n{r2['completion']}\nRT:\n{flat_to_nested(c_flat_only)}")

        ok1, err1 = validate_trace(c_flat_only)
        ok2, err2 = validate_trace(c_v2_anchor)
        assert ok1, f"v3_flat_only invalid: {err1}"
        assert ok2, f"v2_anchor invalid: {err2}"

        r_fo = dict(r3)
        r_fo["completion"] = c_flat_only
        flat_only_rows.append(r_fo)

        r_v2a = dict(r2)
        r_v2a["completion"] = c_v2_anchor
        v2_anchor_rows.append(r_v2a)

    for path, rows in ((OUT_FLAT_ONLY, flat_only_rows), (OUT_V2_ANCHOR, v2_anchor_rows)):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows)} validated rows -> {path}")

    print(f"Exact 2x2 algebraic round-trip verified on {roundtrip_exact}/1400 rows (100.0%).")


if __name__ == "__main__":
    main()
