#!/usr/bin/env python3
"""Keep content images out of the pruned PicGo image host.

`adongwanai/Awesome-Awesome-LLMs` is used as a PicGo upload target and is
periodically cleaned ("Remove images older than three months", 2026-09-22),
so images referenced from there break after a few months. Content images
should be committed next to the document instead (e.g. `docs/*/assets/`).
"""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CONTENT_ROOTS = (
    REPO_ROOT / "docs",
    REPO_ROOT / "projects",
    REPO_ROOT / "resources",
    REPO_ROOT / "examples",
)
SOURCE_SUFFIXES = {".md", ".mdx", ".html"}
EXCLUDED_PARTS = {".git", "node_modules", "dist", "archive"}
PRUNED_HOSTS = (
    "raw.githubusercontent.com/adongwanai/Awesome-Awesome-LLMs/",
    "github.com/adongwanai/Awesome-Awesome-LLMs/raw/",
)


def source_files() -> list[Path]:
    files: list[Path] = []
    for root in CONTENT_ROOTS:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.suffix in SOURCE_SUFFIXES and not EXCLUDED_PARTS.intersection(path.parts):
                files.append(path)
    return sorted(files)


def main() -> int:
    problems: list[str] = []
    files = source_files()
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if any(host in line for host in PRUNED_HOSTS):
                problems.append(f"{path.relative_to(REPO_ROOT)}:{number}")

    if problems:
        print("Images hosted on the pruned PicGo repository (commit them next to the document instead):")
        for problem in problems:
            print(f"- {problem}")
        return 1

    print(f"Image hosting check passed for {len(files)} content file(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
