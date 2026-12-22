import json
import re
import sys
from pathlib import Path
from typing import Tuple, List

VALID_TAGS = {"[certain]", "[presumed]", "[possible]", "[negated]", "[deceptive]"}
TAG_PATTERN = re.compile(r"\[(certain|presumed|possible|negated|deceptive)\]\s*$")
ENV_PATTERN = re.compile(r"^ENV\s+(WORLD|BEL\(.+\)|BEL\[.+\]):$")
PRETENCE_START = re.compile(r"^PRETENCE\([a-zA-Z0-9_]+\):$")
MAP_OUT_PATTERN = re.compile(r"^MAP_OUT\s*->\s*ENV\s+(WORLD|BEL\(.+\)|BEL\[.+\]):$")
QUERY_PATTERN = re.compile(r"^QUERY(\s+\d+)?:\s+.+\s+IN\s+ENV\s+(WORLD|BEL\(.+\)|BEL\[.+\])$")
DERIVE_PATTERN = re.compile(r"^DERIVE:\s+.+\[(certain|presumed|possible|negated)\]$")
TRANSITION_PREFIXES = (
    "OBSERVE(",
    "NOT_OBSERVED(",
    "SECRET_OBSERVE(",
    "OVERRIDE ",
    "HEAR(",
    "TELL(",
    "DISTRUST(",
    "IMPLIES:",
)


def extract_thought(text: str) -> str:
    match = re.search(r"<thought>(.*?)</thought>", text, re.DOTALL)
    return match.group(1).strip() if match else ""


def validate_trace(text: str) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    thought = extract_thought(text)
    if not thought:
        return False, ["Missing <thought>...</thought> block."]

    lines = [line.strip() for line in thought.splitlines() if line.strip()]
    has_env = False
    has_query = False
    has_derive = False
    in_pretence = False

    for idx, line in enumerate(lines, start=1):
        if ENV_PATTERN.match(line):
            if in_pretence:
                errors.append(f"Line {idx}: Opened new ENV before closing PRETENCE with MAP_OUT.")
            has_env = True
            continue

        if PRETENCE_START.match(line):
            if in_pretence:
                errors.append(f"Line {idx}: Nested PRETENCE blocks are not allowed in MSN-Lite.")
            in_pretence = True
            continue

        if MAP_OUT_PATTERN.match(line):
            if not in_pretence:
                errors.append(f"Line {idx}: MAP_OUT found without an open PRETENCE block.")
            in_pretence = False
            continue

        if QUERY_PATTERN.match(line):
            if in_pretence:
                errors.append(f"Line {idx}: QUERY found inside unclosed PRETENCE block.")
            has_query = True
            continue

        if DERIVE_PATTERN.match(line):
            has_derive = True
            continue

        # Standard proposition or state-transition line
        if line.startswith(TRANSITION_PREFIXES):
            if "NOT_OBSERVED(" in line:
                continue
            if not TAG_PATTERN.search(line):
                errors.append(f"Line {idx}: Transition missing certainty tag -> {line}")
            continue

        if not TAG_PATTERN.search(line):
            errors.append(f"Line {idx}: Proposition missing valid certainty tag {VALID_TAGS} -> {line}")

    if in_pretence:
        errors.append("Unclosed PRETENCE block (missing MAP_OUT).")
    if not has_env:
        errors.append("Trace must declare at least one ENV block.")
    if not has_query:
        errors.append("Trace must contain at least one QUERY line.")
    if not has_derive:
        errors.append("Trace must contain at least one DERIVE line.")

    return len(errors) == 0, errors


def validate_jsonl(filepath: Path) -> None:
    total, valid = 0, 0
    with filepath.open("r", encoding="utf-8") as f:
        for i, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            total += 1
            row = json.loads(raw)
            completion = row.get("completion", row.get("text", ""))
            ok, errs = validate_trace(completion)
            if ok:
                valid += 1
            else:
                print(f"[FAIL] Row {i}:")
                for e in errs:
                    print(f"  - {e}")

    print(f"\nValidated {total} rows: {valid}/{total} passed ({(valid / max(total, 1)) * 100:.1f}%).")
    if valid < total:
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python schema/validate_msn.py <path_to_jsonl>")
        sys.exit(1)
    validate_jsonl(Path(sys.argv[1]))
