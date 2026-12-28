from pathlib import Path

import pytest

from taskbench import llm
from taskbench.cli import main
from taskbench.tasks import discover


def test_extract_code_takes_last_valid_block() -> None:
    reply = "text\n```python\nx = (\n```\nmore\n```python\ndef f():\n    return 1\n```\nbye"
    assert llm.extract_code(reply) == "def f():\n    return 1\n"
    assert llm.extract_code("no code here") is None


def test_prompt_contains_task_and_starter() -> None:
    task = discover()[0]
    prompt = llm.build_prompt(task)
    assert "## Interface" in prompt and "def estimate_and_fit" in prompt


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_solve_skips_without_credentials(monkeypatch, tmp_path: Path, provider: str) -> None:
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    outcomes = llm.solve(discover()[:2], provider, "some-model", tmp_path)
    assert {o.status for o in outcomes} == {"skipped"}
    assert main(["solve", "--provider", provider, "--out", str(tmp_path)]) == 0
    assert not any(tmp_path.rglob("solution.py"))
