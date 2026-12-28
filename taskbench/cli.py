"""Command line interface: python -m taskbench <command>."""

from __future__ import annotations

import argparse
from pathlib import Path

from taskbench import report
from taskbench.harness import run_suite
from taskbench.tasks import discover


def _task_list(arg: str | None) -> list[str] | None:
    return [t.strip() for t in arg.split(",") if t.strip()] if arg else None


def _tasks_meta() -> dict[str, dict[str, str]]:
    return {t.task_id: {"title": t.title, "flaw": t.flaw, "detection": t.detection} for t in discover()}


def cmd_list(args: argparse.Namespace) -> int:
    for t in discover():
        print(f"{t.task_id:28s} {t.title}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    tasks = discover(_task_list(args.tasks))
    suite = run_suite(tasks, args.solver, jobs=args.jobs, label=args.label)
    data = suite.to_dict()
    out = Path(args.out)
    json_path, html_path = out / f"{suite.solver}.json", out / f"{suite.solver}.html"
    report.write_json(data, json_path)
    report.write_html([data], _tasks_meta(), html_path)

    print(f"\nsolver: {suite.solver}   tasks: {len(tasks)}   wall time: {suite.seconds:.1f}s\n")
    print(f"{'task':28s} {'result':6s} {'score':>5s}  failed checks")
    for r in suite.results:
        failed = ", ".join(r.failed_checks()) or "-"
        if r.error:
            failed = f"{failed} ({r.error[:70]})"
        print(f"{r.task_id:28s} {'PASS' if r.passed else 'FAIL':6s} {r.score:5.2f}  {failed}")
    print(f"\npassed {suite.passed}/{len(tasks)}   mean score {suite.mean_score:.2f}")
    print(f"wrote {json_path} and {html_path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    suites = [report.load_json(Path(p)) for p in args.results]
    if args.html:
        report.write_html(suites, _tasks_meta(), Path(args.html))
        print(f"wrote {args.html}")
    if args.png:
        report.write_chart(suites, Path(args.png))
        print(f"wrote {args.png}")
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    from taskbench.llm import solve

    tasks = discover(_task_list(args.tasks))
    outcomes = solve(tasks, args.provider, args.model, Path(args.out))
    for o in outcomes:
        print(f"{o.task_id:28s} {o.status:8s} {o.detail}")
    if all(o.status == "skipped" for o in outcomes):
        print("\nLLM solver skipped (no credentials). The benchmark itself needs none:"
              "\n  python -m taskbench run --solver reference")
        return 0
    print(f"\nnext: python -m taskbench run --solver {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="taskbench", description="ML-engineering tasks with hidden flaws and objective graders.")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list tasks").set_defaults(func=cmd_list)

    run = sub.add_parser("run", help="grade a solver across tasks")
    run.add_argument("--solver", required=True, help="reference | starter | path to <dir>/<task_id>/solution.py")
    run.add_argument("--tasks", help="comma-separated task ids (default: all)")
    run.add_argument("--jobs", type=int, default=4, help="tasks graded in parallel")
    run.add_argument("--out", default="results", help="output directory")
    run.add_argument("--label", help="name used in reports (default: solver name)")
    run.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="combine result files into one HTML scorecard and/or PNG chart")
    rep.add_argument("results", nargs="+")
    rep.add_argument("--html")
    rep.add_argument("--png")
    rep.set_defaults(func=cmd_report)

    solve = sub.add_parser("solve", help="ask a hosted model to write submissions (optional)")
    solve.add_argument("--provider", choices=["openai", "anthropic"], required=True)
    solve.add_argument("--model", help="model name (required for openai)")
    solve.add_argument("--tasks")
    solve.add_argument("--out", default="submissions/llm")
    solve.set_defaults(func=cmd_solve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
