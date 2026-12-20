#!/usr/bin/env python3
"""Check the resume and project-story self-check example script."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "docs" / "04-interview" / "examples" / "resume_storytelling_check.py"


def load_module():
    spec = importlib.util.spec_from_file_location("resume_storytelling_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # dataclasses looks the module up in sys.modules while processing the
    # class (Python 3.11 with postponed annotations), so register it first.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def check_scoring(failures: list[str]) -> None:
    module = load_module()

    strong = module.check_resume_bullet(
        "基于 LangGraph + FastAPI + Milvus 搭建企业知识库 Agent 服务，"
        "通过混合检索和 rerank 将 Recall@5 从 68% 提升到 84%，并接入评估集回归。"
    )
    if strong.score != 100 or strong.warnings:
        failures.append(f"strong resume bullet should score 100 without warnings, got {strong}")

    weak = module.check_resume_bullet("负责项目")
    expected = {
        "missing_agent_keywords",
        "missing_action",
        "missing_metric",
        "weak_word_without_evidence",
        "too_short",
    }
    if set(weak.warnings) != expected or weak.score != 10:
        failures.append(f"weak resume bullet should trigger all checks and score 10, got {weak}")

    empty_story = module.check_project_story("")
    if empty_story.score != 0 or "story_too_short" not in empty_story.warnings:
        failures.append(f"empty story should score 0 and be too short, got {empty_story}")


def check_cli(failures: list[str]) -> None:
    for mode in ("resume", "story"):
        demo = run_cli("--mode", mode)
        if demo.returncode != 0 or "内置示例" not in demo.stdout or "score: 100" not in demo.stdout:
            failures.append(f"--mode {mode} without --text should label and score the demo: {demo.stdout!r}")

        for blank in ("", "   "):
            result = run_cli("--mode", mode, "--text", blank)
            if result.returncode != 2 or "score:" in result.stdout:
                failures.append(
                    f"--mode {mode} --text {blank!r} should exit 2 without a score, "
                    f"got code {result.returncode} and {result.stdout!r}"
                )

    custom = run_cli("--mode", "resume", "--text", "abc")
    if custom.returncode != 0 or "score: 25" not in custom.stdout or "内置示例" in custom.stdout:
        failures.append(f"custom --text should be scored as given: {custom.stdout!r}")


def main() -> int:
    failures: list[str] = []
    check_scoring(failures)
    check_cli(failures)

    if failures:
        print("Resume storytelling check test failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("Resume storytelling check test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
