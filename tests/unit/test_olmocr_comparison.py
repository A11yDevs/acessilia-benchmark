import sys

import pytest

from acessilia_benchmark import cli
from acessilia_benchmark.services import comparison, olmocr


def compare_summaries(workspace, monkeypatch, base, candidate, tolerance=0):
    plan = {
        "dataset": "olmocr-bench",
        "dataset_revision": "r",
        "fixture": False,
        "window_size": 1,
        "evaluator": {"commit": "c"},
        "environment_lock_sha256": "lock",
        "input_sha256": {},
        "reference_sha256": {},
        "cases": [
            {"id": key, "prediction": key + ".md", "images": []} for key in base["case_metrics"]
        ],
    }

    def load(_, name, profile):
        return plan, {
            "coverage": {"cases": len(plan["cases"]), "unique_pages": len(plan["cases"])},
            "overall_details": {"protocol": "Ai2"},
            **(base if name == "base" else candidate),
        }

    monkeypatch.setattr(comparison, "_load", load)
    return comparison.compare(workspace, "base", "candidate", tolerance=tolerance)


def test_swapped_failures_trigger_case_regression_and_cli_exit(workspace, monkeypatch):
    tests = {
        key + str(i): (key + ".pdf", "group.jsonl") for key in ("a/pdf", "b/pdf") for i in range(2)
    }
    groups = {"group.jsonl": {"passed": 3, "tests": 4}}

    def summary(key):
        failed = [{"id": key + "0", "pdf": key + ".pdf"}]
        return {
            "overall": 75,
            "by_group": groups,
            "metrics": {"group.jsonl": {"pass_rate": 0.75}},
            "case_metrics": olmocr.case_metrics(tests, failed, groups),
        }

    base, candidate = summary("a/pdf"), summary("b/pdf")
    result = compare_summaries(workspace, monkeypatch, base, candidate)
    assert result["quality_regressions"] == ["case/b/pdf/olmocr/pass_rate"]
    assert result["case_highlights"]["largest_regressions"][0]["case_id"] == "b/pdf"
    assert result["metrics"]["overall"]["gain_points"] == 0
    monkeypatch.setattr(cli.Workspace, "discover", lambda: workspace)
    monkeypatch.setattr(
        sys, "argv", ["benchmark", "compare", "base", "candidate", "--fail-on-regression"]
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    del candidate["case_metrics"]
    with pytest.raises(ValueError, match="por PDF"):
        compare_summaries(workspace, monkeypatch, base, candidate)


@pytest.mark.parametrize("ids", [["missing"], ["a", "a"], ["b"], []])
def test_invalid_failed_assertions_are_rejected(ids):
    tests = {"a": ("x.pdf", "first"), "b": ("x.pdf", "second")}
    groups = {"first": {"tests": 1, "passed": 0}, "second": {"tests": 1, "passed": 1}}
    with pytest.raises(ValueError):
        olmocr.case_metrics(tests, [{"id": key, "pdf": "x.pdf"} for key in ids], groups)
