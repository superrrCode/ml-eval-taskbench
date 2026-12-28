from pathlib import Path

from taskbench import report


def test_html_scorecard(reference_suite, starter_suite, tmp_path: Path) -> None:
    suites = [reference_suite.to_dict(), starter_suite.to_dict()]
    meta = {"t01_selection_before_cv": {"title": "T <1>", "flaw": "f & g", "detection": "d"}}
    html = report.render_html(suites, meta)
    assert html.count("<div class='task'>") == len(reference_suite.results)
    assert "PASS" in html and "FAIL" in html
    assert "T &lt;1&gt;" in html and "f &amp; g" in html  # escaped


def test_json_round_trip_and_chart(reference_suite, tmp_path: Path) -> None:
    path = tmp_path / "ref.json"
    report.write_json(reference_suite.to_dict(), path)
    loaded = report.load_json(path)
    assert loaded["tasks_passed"] == reference_suite.passed
    png = tmp_path / "chart.png"
    report.write_chart([loaded], png)
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
