from pathlib import Path

from taskbench.cli import main


def test_list(capsys) -> None:
    assert main(["list"]) == 0
    assert "t08_rolling_window_leak" in capsys.readouterr().out


def test_run_single_task_writes_reports(tmp_path: Path, capsys) -> None:
    code = main(["run", "--solver", "reference", "--tasks", "t03_grouped_cv", "--out", str(tmp_path)])
    assert code == 0
    assert (tmp_path / "reference.json").exists() and (tmp_path / "reference.html").exists()
    assert "passed 1/1" in capsys.readouterr().out


def test_report_command(tmp_path: Path) -> None:
    main(["run", "--solver", "starter", "--tasks", "t03_grouped_cv", "--out", str(tmp_path)])
    out_png, out_html = tmp_path / "c.png", tmp_path / "c.html"
    assert main(["report", str(tmp_path / "starter.json"), "--png", str(out_png), "--html", str(out_html)]) == 0
    assert out_png.exists() and out_html.exists()
