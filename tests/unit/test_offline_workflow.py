"""End-to-end CLI contract using only versioned local fixtures."""

import shutil
import sys
from pathlib import Path

import pytest

from acessilia_benchmark.core.workspace import Workspace
from acessilia_benchmark.io import digest, read, seal, verify_seal, write
from acessilia_benchmark.processes import ProcessResult
from acessilia_benchmark.services import evaluation

REPOSITORY = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY / "tests/fixtures/offline_workflow"


@pytest.fixture
def offline_workspace(workspace):
    """Install a frozen four-case snapshot without downloading public datasets."""
    registry_path = REPOSITORY / "datasets/registry.json"
    evaluator_spec = read(registry_path)["datasets"]["omnidocbench"]["evaluator"]
    revision = "offline-fixture-v1"
    snapshot = workspace.data / "omnidocbench" / revision
    snapshot.mkdir(parents=True)
    shutil.copyfile(FIXTURE / "OmniDocBench.json", snapshot / "OmniDocBench.json")
    shutil.copytree(FIXTURE / "images", snapshot / "images")
    files = [
        {
            "path": path.relative_to(snapshot).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        }
        for path in sorted(snapshot.rglob("*"))
        if path.is_file()
    ]
    spec = {
        "evaluator": evaluator_spec,
        "repo_id": "local/offline-workflow-fixture",
        "revision": revision,
        "split": "test",
        "source": "local versioned fixture",
        "expected_files": len(files),
        "expected_bytes": sum(item["bytes"] for item in files),
    }
    write(
        workspace.root / "datasets/registry.json",
        {"schema_version": 1, "datasets": {"omnidocbench": spec}},
    )
    write(
        snapshot / "download-manifest.json",
        {
            "schema_version": 1,
            "dataset_id": "omnidocbench",
            "repo_id": spec["repo_id"],
            "revision": revision,
            "split": "test",
            "files": files,
        },
    )
    workspace.evaluation_python.parent.mkdir(parents=True)
    workspace.evaluation_python.write_text("offline fixture evaluator\n", encoding="utf-8")
    return workspace


@pytest.fixture
def deterministic_evaluator(monkeypatch):
    """Stub the pinned evaluator process while preserving its input/output contract."""

    monkeypatch.setattr(
        evaluation,
        "evaluator",
        lambda *_: (
            FIXTURE,
            {"commit": "offline-fixture-evaluator-v1", "entrypoint": "evaluate.py"},
        ),
    )
    monkeypatch.setattr(
        evaluation, "runtime_versions", lambda *args, **kwargs: {"python": "fixture"}
    )
    monkeypatch.setattr(evaluation.subprocess, "run", lambda *args, **kwargs: None)

    def run(command, log, **kwargs):
        config_path = Path(command[command.index("--config") + 1])
        config = read(config_path)["end2end_eval"]["dataset"]
        predictions = Path(config["prediction"]["data_path"])
        ground_truth = read(Path(config["ground_truth"]["data_path"]))
        result_dir = Path(kwargs["cwd"]) / "result"
        scores = {}
        text_rows = []
        table_rows = []
        formula_rows = []
        order_rows = []
        for page in ground_truth:
            image = Path(page["page_info"]["image_path"]).name
            case_id = Path(image).stem
            expected = next(
                block["text"]
                for block in page["layout_dets"]
                if block["category_type"] == "text_block"
            )
            prediction = (predictions / f"{case_id}.md").read_text(encoding="utf-8").strip()
            distance = (
                0.0 if prediction == expected else 0.5 if prediction.startswith("partial") else 1.0
            )
            scores[image] = distance
            text_rows.append(
                {
                    "img_id": image,
                    "gt": expected,
                    "pred": prediction,
                    "metric": {"Edit_dist": distance},
                }
            )
            table_rows.append(
                {
                    "img_id": image,
                    "gt": "table",
                    "pred": "table",
                    "metric": {"TEDS": 1 - distance, "Edit_dist": distance},
                }
            )
            formula_rows.append(
                {"img_id": image, "gt": "x", "pred": "x", "metric": {"Edit_dist": distance}}
            )
            order_rows.append(
                {"img_id": image, "gt": "order", "pred": "order", "metric": {"Edit_dist": distance}}
            )
        average = sum(scores.values()) / len(scores)
        metrics = {
            "text_block": {"all": {"Edit_dist": {"ALL_page_avg": average}}},
            "table": {
                "all": {"TEDS": {"ALL": 1 - average}, "Edit_dist": {"ALL_page_avg": average}}
            },
            "display_formula": {"all": {"Edit_dist": {"ALL_page_avg": average}}},
            "reading_order": {"all": {"Edit_dist": {"ALL_page_avg": average}}},
        }
        write(result_dir / "offline_metric_result.json", metrics)
        write(result_dir / "offline_text_block_result.json", text_rows)
        write(result_dir / "offline_text_block_per_page_edit.json", scores)
        write(result_dir / "offline_table_result.json", table_rows)
        write(result_dir / "offline_display_formula_result.json", formula_rows)
        write(result_dir / "offline_reading_order_result.json", order_rows)
        write(result_dir / "offline_reading_order_per_page_edit.json", scores)
        Path(log).write_text("deterministic local evaluator completed\n", encoding="utf-8")
        return ProcessResult(0, 0.01, False)

    monkeypatch.setattr(evaluation, "run_logged", run)
    return run


def _run_cli(monkeypatch, workspace: Workspace, *args):
    from acessilia_benchmark import cli

    monkeypatch.setattr(cli.Workspace, "discover", lambda: workspace)
    monkeypatch.setattr(sys, "argv", ["acessilia-benchmark", *args])
    cli.main()


@pytest.mark.parametrize("legacy_candidate", [False, True])
def test_four_cli_commands_are_reproducible_without_network_or_inference(
    offline_workspace, deterministic_evaluator, monkeypatch, tmp_path, legacy_candidate
):
    workspace = offline_workspace
    base_source = FIXTURE / "predictions/base"
    candidate_source = FIXTURE / "predictions/candidate"

    for name, source in (("offline-base", base_source), ("offline-candidate", candidate_source)):
        _run_cli(monkeypatch, workspace, "prepare", "omnidocbench", "--run", name)
        if legacy_candidate and name == "offline-candidate":
            plan_path = workspace.run_dir(name) / "plan.json"
            plan = read(plan_path)
            for case in plan["cases"]:
                del case["reference_index"]
            original = workspace.run_dir("offline-base") / "ground-truth.json"
            plan["reference_sha256"] = {str(original): digest(original)}
            write(plan_path, plan)
            seal(plan_path)
        _run_cli(
            monkeypatch,
            workspace,
            "import-predictions",
            "--run",
            name,
            "--source",
            str(source),
            "--label",
            name,
        )
        _run_cli(monkeypatch, workspace, "evaluate", "--run", name, "--profile", "basic")

    json_output = tmp_path / "comparison.json"
    html_output = tmp_path / "comparison.html"
    _run_cli(
        monkeypatch,
        workspace,
        "compare",
        "offline-base",
        "offline-candidate",
        "--profile",
        "basic",
        "--output",
        str(json_output),
        "--html-output",
        str(html_output),
    )

    base_summary = read(workspace.run_dir("offline-base") / "basic/summary.json")
    candidate_summary = read(workspace.run_dir("offline-candidate") / "basic/summary.json")
    comparison = read(json_output)
    coverage = candidate_summary["component_coverage"]["text_block"]
    assert base_summary["case_metrics"]["page-0"]["text_block"]["Edit_dist"] == 0
    assert candidate_summary["case_metrics"]["page-0"]["text_block"]["Edit_dist"] == 0.5
    assert candidate_summary["case_metrics"]["page-1"]["text_block"]["Edit_dist"] == 1
    assert candidate_summary["case_metrics"]["page-3"]["text_block"]["Edit_dist"] == 1
    assert coverage["applicable_cases"] == 4
    assert coverage["metrics"]["Edit_dist"]["scored_applicable_cases"] == 4
    assert coverage["empty_prediction_cases"] == 1
    assert "case/page-0/text_block/Edit_dist" in comparison["quality_regressions"]
    report = (workspace.run_dir("offline-candidate") / "basic/report.html").read_text()
    assert "Melhores e piores casos por métrica" in report
    assert "1 previsões vazias" in report
    assert "<meter" in report
    html = html_output.read_text(encoding="utf-8")
    assert 'role="img"' in html
    assert "Estado por caso" in html
    assert "Previsões vazias" in html
    assert "<table>" in html
    assert 'src="https://' not in html
    assert 'href="https://' not in html


def test_import_rejects_a_missing_frozen_prediction(offline_workspace, monkeypatch):
    workspace = offline_workspace
    _run_cli(monkeypatch, workspace, "prepare", "omnidocbench", "--run", "missing-case")
    source = workspace.root / "incomplete-predictions"
    shutil.copytree(FIXTURE / "predictions/base", source)
    (source / "page-2.md").unlink()
    with pytest.raises(SystemExit) as error:
        _run_cli(
            monkeypatch,
            workspace,
            "import-predictions",
            "--run",
            "missing-case",
            "--source",
            str(source),
            "--label",
            "incomplete",
        )
    assert error.value.code == 1
    assert not (workspace.run_dir("missing-case") / "prediction-manifest.json").exists()


@pytest.mark.parametrize(
    "bad_output, expected_failure",
    [
        (None, "evaluator_process"),
        ("metric", "evaluation_validation"),
        ("table", "evaluation_validation"),
    ],
)
def test_failed_evaluator_is_not_reported_as_quality(
    offline_workspace, deterministic_evaluator, monkeypatch, bad_output, expected_failure
):
    workspace = offline_workspace
    _run_cli(monkeypatch, workspace, "prepare", "omnidocbench", "--run", "failed-eval")
    _run_cli(
        monkeypatch,
        workspace,
        "import-predictions",
        "--run",
        "failed-eval",
        "--source",
        str(FIXTURE / "predictions/base"),
        "--label",
        "fixture",
    )

    def fail(command, log, **kwargs):
        if bad_output is not None:
            result = deterministic_evaluator(command, log, **kwargs)
            path = Path(kwargs["cwd"]) / "result" / f"offline_{bad_output}_result.json"
            write(path, [0])
            return result
        Path(log).write_text("fixture evaluator failure\n", encoding="utf-8")
        return ProcessResult(1, 0.01, False)

    monkeypatch.setattr(evaluation, "run_logged", fail)
    with pytest.raises(SystemExit) as error:
        _run_cli(monkeypatch, workspace, "evaluate", "--run", "failed-eval", "--profile", "basic")
    assert error.value.code == 1
    artifacts = workspace.run_dir("failed-eval") / "basic"
    verify_seal(artifacts / "execution.json")
    assert read(artifacts / "execution.json")["status"] == "failed"
    assert read(artifacts / "execution.json")["failure_kind"] == expected_failure
    assert not (artifacts / "summary.json").exists()
