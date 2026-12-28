"""Optional solver that asks a hosted model to write each solution.py.

Two backends:
  openai     - any OpenAI-compatible /chat/completions endpoint (OpenAI, vLLM,
               Ollama, OpenRouter, ...). Needs OPENAI_API_KEY and --model;
               OPENAI_BASE_URL overrides the endpoint.
  anthropic  - the official `anthropic` Python SDK (pip install anthropic).
               Needs ANTHROPIC_API_KEY.

Nothing here runs unless you call `python -m taskbench solve`. With no key set
the command prints a message and exits without error.
"""

from __future__ import annotations

import ast
import json
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from taskbench.tasks import Task

SYSTEM_PROMPT = (
    "You are an ML engineer fixing a pipeline. Read the task and the starter code. "
    "Reply with the complete new contents of solution.py in one ```python code block, "
    "followed by at most three sentences explaining the fix."
)


@dataclass
class SolveOutcome:
    task_id: str
    status: str  # "written", "skipped", "error"
    detail: str = ""


def build_prompt(task: Task) -> str:
    starter = task.starter_solution.read_text()
    return f"{task.instructions}\n\n## starter/solution.py\n\n```python\n{starter}```\n"


def extract_code(reply: str) -> str | None:
    """Return the last python code block that parses, or None."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.DOTALL)
    for block in reversed(blocks):
        try:
            ast.parse(block)
            return block
        except SyntaxError:
            continue
    return None


def _openai_chat(prompt: str, model: str, timeout: float) -> str:
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - user-configured endpoint
        payload = json.loads(resp.read())
    return payload["choices"][0]["message"]["content"]


def _anthropic_chat(prompt: str, model: str, timeout: float) -> str:
    import anthropic  # optional dependency

    client = anthropic.Anthropic(timeout=timeout)
    response = client.messages.create(
        model=model,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("model declined the request")
    return "".join(block.text for block in response.content if block.type == "text")


def available(provider: str) -> tuple[bool, str]:
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            return False, "OPENAI_API_KEY is not set"
        return True, ""
    if provider == "anthropic":
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            return False, "ANTHROPIC_API_KEY is not set"
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False, "the anthropic package is not installed (pip install anthropic)"
        return True, ""
    return False, f"unknown provider {provider!r}"


def solve(tasks: list[Task], provider: str, model: str | None, out_dir: Path, timeout: float = 600) -> list[SolveOutcome]:
    ok, reason = available(provider)
    if not ok:
        return [SolveOutcome(t.task_id, "skipped", reason) for t in tasks]
    if not model:
        return [SolveOutcome(t.task_id, "skipped", "--model is required") for t in tasks]
    chat = _openai_chat if provider == "openai" else _anthropic_chat

    outcomes = []
    for task in tasks:
        dest = out_dir / task.task_id
        dest.mkdir(parents=True, exist_ok=True)
        try:
            reply = chat(build_prompt(task), model, timeout)
        except Exception as exc:  # noqa: BLE001 - report and continue with the next task
            outcomes.append(SolveOutcome(task.task_id, "error", f"{type(exc).__name__}: {exc}"[:300]))
            continue
        (dest / "response.md").write_text(reply)
        code = extract_code(reply)
        if code is None:
            outcomes.append(SolveOutcome(task.task_id, "error", "no parseable python block in reply"))
            continue
        (dest / "solution.py").write_text(code)
        outcomes.append(SolveOutcome(task.task_id, "written", str(dest / "solution.py")))
    (out_dir / "meta.json").write_text(json.dumps({"provider": provider, "model": model}, indent=2))
    return outcomes
