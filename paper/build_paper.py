"""One-command reproducible paper builder: regenerates vector figures from outputs/ and compiles paper/main.pdf.

Usage:
  .venv\\Scripts\\python.exe paper/build_paper.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from pypdf import PdfReader

PAPER_DIR = Path(__file__).resolve().parent
ROOT = PAPER_DIR.parent
TECTONIC = ROOT / ".tools" / "tectonic.exe"


def main() -> None:
    # 1. Regenerate figures & verified metrics directly from outputs/
    print("[1/2] Regenerating figures from outputs/ ...", flush=True)
    subprocess.run([sys.executable, str(PAPER_DIR / "build_figures.py")], check=True, cwd=str(ROOT))

    # 2. Compile paper/main.tex -> paper/main.pdf via Tectonic
    if not TECTONIC.exists():
        raise SystemExit(f"Tectonic binary not found at {TECTONIC}")
    print("[2/2] Compiling paper/main.tex via Tectonic ...", flush=True)
    subprocess.run(
        [str(TECTONIC), "-X", "compile", str(PAPER_DIR / "main.tex"), "--keep-logs"],
        check=True,
        cwd=str(PAPER_DIR),
    )

    pdf_path = PAPER_DIR / "main.pdf"
    reader = PdfReader(str(pdf_path))
    print(f"[done] Built {pdf_path} ({len(reader.pages)} pages, {pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
