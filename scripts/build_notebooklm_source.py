"""Build NOTEBOOKLM_FULL_SOURCE.txt containing only pure production source code."""

from __future__ import annotations

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SOURCE_FILES = [
    "src/__init__.py",
    "src/autograd.py",
    "src/tensor.py",
    "src/layer.py",
    "src/optimizer.py",
    "src/grad_check.py",
    "src/data.py",
    "gradient_check.py",
    "train_xor.py",
    "experiment_init.py",
    "train_mnist.py",
]


def build_notebooklm_source(output_filename: str = "NOTEBOOKLM_FULL_SOURCE.txt") -> str:
    """Concatenate pure production Python files with clear headers into one .txt file."""
    out_path = os.path.join(ROOT_DIR, output_filename)
    sections = [
        "=" * 80,
        "CODYSSEY A6-01 — PURE PRODUCTION SOURCE CODE (FOR GOOGLE NOTEBOOKLM)",
        "Included: src/*.py (with 2-tier comments) + runnable mission entrypoints",
        "Excluded: tests/, prompt templates, markdown guides",
        "=" * 80,
        "",
    ]

    for rel_path in SOURCE_FILES:
        abs_path = os.path.join(ROOT_DIR, rel_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Expected source file missing: {rel_path}")
        with open(abs_path, "r", encoding="utf-8") as f:
            content = f.read().rstrip()
        sections.append("#" * 80)
        sections.append(f"# FILE: {rel_path}")
        sections.append("#" * 80)
        sections.append(content)
        sections.append("\n")

    full_text = "\n".join(sections)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    return out_path


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    out_path = build_notebooklm_source()
    size = os.path.getsize(out_path)
    print(f"Built {os.path.basename(out_path)} from {len(SOURCE_FILES)} files ({size:,} bytes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
