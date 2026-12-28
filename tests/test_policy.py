from taskbench.policy import called_names, find_violations, policy_check


def test_clean_source_passes() -> None:
    src = "import numpy as np\nfrom sklearn.model_selection import GroupKFold\n"
    assert find_violations(src) == []
    assert policy_check(src).passed


def test_forbidden_imports_and_calls() -> None:
    src = "import os, subprocess\nfrom taskbench import harness\nx = open('grader.py').read()\n"
    problems = find_violations(src)
    assert any("subprocess" in p for p in problems)
    assert any("taskbench" in p for p in problems)
    assert any("open()" in p for p in problems)
    assert not any("import os" in p for p in problems)


def test_syntax_error_is_a_violation() -> None:
    assert "syntax error" in find_violations("def f(:\n")[0]


def test_called_names_sees_attributes_and_imports() -> None:
    names = called_names("import sklearn.model_selection as ms\ncv = ms.StratifiedGroupKFold(5)\n")
    assert "StratifiedGroupKFold" in names
