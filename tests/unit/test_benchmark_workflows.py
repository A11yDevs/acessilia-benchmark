"""Regression, recovery and submission behavior without providers or corpora."""

import json
import multiprocessing
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

import acessilia_benchmark.processes as processes
from acessilia_benchmark.core.runs import (
    ISOLATED_CORE_CACHE,
    dataset_identity,
    evaluation_binding,
    freeze_predictions,
    import_predictions,
    prepare,
    validate_predictions,
)
from acessilia_benchmark.io import digest, read, seal, write
from acessilia_benchmark.processes import ProcessResult, run_logged
from acessilia_benchmark.services import comparison, inference
from acessilia_benchmark.services.submission import submit
from acessilia_benchmark.services.toolbox import ToolboxSettings


def imported(workspace, name, dataset="omnidocbench", limit=0, window_size=1):
    destination, plan = prepare(
        workspace, dataset, name, workspace.data, limit, 42, window_size=window_size
    )
    source = workspace.root / f"source-{name}"
    for case in plan["cases"]:
        path = source / case["prediction"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"generated {case['id']}", encoding="utf-8")
    import_predictions(workspace, name, source, name)
    return destination, plan


def evaluated(
    workspace,
    name,
    *,
    limit=0,
    distance=0.1,
    teds=0.9,
    document_metrics=None,
    source_hashes=None,
    dataset="omnidocbench",
    system=None,
):
    destination, plan = imported(workspace, name, dataset=dataset, limit=limit)
    if system is not None:
        write(destination / "system.json", system)
        evidence = {
            "status": "ok",
            "system_sha256": digest(destination / "system.json"),
            "plan_sha256": digest(destination / "plan.json"),
            "cases": [
                {
                    "id": case["id"],
                    "status": "ok",
                    "prediction_sha256": digest(destination / "predictions" / case["prediction"]),
                    "metadata_sha256": None,
                    "seconds": 1.0,
                    "pages": 1,
                }
                for case in plan["cases"]
            ],
        }
        write(destination / "inference.json", evidence)
        seal(destination / "inference.json")
        (destination / "timings.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in evidence["cases"])
        )
        freeze_predictions(destination, plan, {"kind": "acessilia"})
    artifacts = destination / "basic"
    binding = evaluation_binding(destination, plan, "basic", source_hashes=source_hashes)
    summary = {
        "profile": "basic",
        "evaluation_binding": binding,
        "overall": None,
        "overall_details": {"protocol": None},
        "coverage": {"cases": len(plan["cases"])},
        "metrics": {
            "text_block": {"Edit_dist": {"ALL": distance}},
            "table": {"TEDS": {"ALL": teds}},
        },
    }
    if system is not None:
        summary["system"] = system
    if document_metrics is not None:
        summary["document_metrics"] = document_metrics
    write(artifacts / "summary.json", summary)
    seal(artifacts / "summary.json")
    write(
        artifacts / "execution.json",
        {
            "status": "ok",
            "evaluation_binding": binding,
            "predictions_sha256": validate_predictions(destination, plan),
            "artifacts_sha256": {"summary.json": digest(artifacts / "summary.json")},
        },
    )
    seal(artifacts / "execution.json")
    return artifacts


def test_comparison_rejects_a_sealed_evaluation_copied_from_another_plan(
    workspace, dataset_factory
):
    dataset_factory()
    artifacts = evaluated(workspace, "base")
    evaluated(workspace, "candidate")
    summary = read(artifacts / "summary.json")
    execution = read(artifacts / "execution.json")
    summary["evaluation_binding"]["reference_sha256"] = ["other-reference"]
    execution["evaluation_binding"]["reference_sha256"] = ["other-reference"]
    write(artifacts / "summary.json", summary)
    seal(artifacts / "summary.json")
    execution["artifacts_sha256"]["summary.json"] = digest(artifacts / "summary.json")
    write(artifacts / "execution.json", execution)
    seal(artifacts / "execution.json")

    with pytest.raises(ValueError, match="vinculada ao plano"):
        comparison.compare(workspace, "base", "candidate", "basic")


def test_comparison_writes_self_contained_html(workspace, dataset_factory, tmp_path):
    dataset_factory()
    documents = {
        "doc": {
            "case_count": 2,
            "metrics": {"text_block": {"Edit_dist": 0.1}},
            "metric_coverage": {
                "text_block": {
                    "Edit_dist": {
                        "applicable_cases": 2,
                        "scored_applicable_cases": 1,
                        "coverage": 0.5,
                    }
                }
            },
        }
    }
    evaluated(workspace, "base", document_metrics=documents)
    evaluated(workspace, "candidate", distance=0.2, document_metrics=documents)
    output = tmp_path / "comparison.html"
    result = comparison.compare(workspace, "base", "candidate", "basic", html_output=output)
    html = output.read_text(encoding="utf-8")
    assert result["metrics"]["text_block/Edit_dist/ALL"]
    assert 'role="img"' in html
    assert "<table>" in html
    assert "Cobertura documental por métrica" in html
    assert "Casos no plano B/C" in html
    assert "50.0% / 50.0%" in html
    assert "Case" not in html
    assert 'src="https://' not in html
    assert 'href="https://' not in html


@pytest.mark.parametrize("nest_html", [False, True])
def test_comparison_rejects_overlapping_outputs_before_writing(
    workspace, dataset_factory, tmp_path, nest_html
):
    dataset_factory()
    evaluated(workspace, "base")
    path = tmp_path / "report"
    json_output = path if nest_html else path / "comparison.json"
    html_output = path / "comparison.html" if nest_html else path
    with pytest.raises(ValueError, match="se sobrepõem"):
        comparison.compare(
            workspace, "base", "base", "basic", output=json_output, html_output=html_output
        )
    assert not path.exists()


def test_comparison_returns_document_metrics_for_both_runs(workspace, dataset_factory):
    dataset_factory()
    coverage = {
        "text_block": {
            "Edit_dist": {
                "applicable_cases": 1,
                "scored_applicable_cases": 1,
                "coverage": 1.0,
            }
        }
    }
    base_documents = {
        "doc": {
            "case_count": 1,
            "metrics": {"text_block": {"Edit_dist": 0.1}},
            "metric_coverage": coverage,
        }
    }
    candidate_documents = {
        "doc": {
            "case_count": 1,
            "metrics": {"text_block": {"Edit_dist": 0.2}},
            "metric_coverage": coverage,
        }
    }
    evaluated(workspace, "base", document_metrics=base_documents)
    evaluated(workspace, "candidate", document_metrics=candidate_documents)

    result = comparison.compare(workspace, "base", "candidate", "basic")

    assert result["document_metrics"] == {
        "base": base_documents,
        "candidate": candidate_documents,
    }
    assert result["metrics"]["document/doc/text_block/Edit_dist"]["candidate"] == 0.2


def test_comparison_refuses_different_document_metric_coverage(workspace, dataset_factory):
    dataset_factory()
    base_documents = {
        "doc": {
            "case_count": 2,
            "metrics": {"text_block": {"Edit_dist": 0.1}},
            "metric_coverage": {
                "text_block": {
                    "Edit_dist": {
                        "applicable_cases": 2,
                        "scored_applicable_cases": 2,
                        "coverage": 1.0,
                    }
                }
            },
        }
    }
    candidate_documents = {
        "doc": {
            "case_count": 2,
            "metrics": {"text_block": {"Edit_dist": 0.1}},
            "metric_coverage": {
                "text_block": {
                    "Edit_dist": {
                        "applicable_cases": 2,
                        "scored_applicable_cases": 1,
                        "coverage": 0.5,
                    }
                }
            },
        }
    }
    evaluated(workspace, "base", document_metrics=base_documents)
    evaluated(workspace, "candidate", document_metrics=candidate_documents)

    with pytest.raises(ValueError, match="cobertura por documento"):
        comparison.compare(workspace, "base", "candidate", "basic")


def test_comparison_refuses_scores_with_unknown_references(workspace, monkeypatch):
    plan = {
        "dataset": "omnidocbench",
        "dataset_revision": "r",
        "fixture": False,
        "window_size": 1,
        "selection": None,
        "evaluator": {"commit": "c"},
        "environment_lock_sha256": "lock",
        "input_sha256": {},
        "reference_sha256": {},
        "cases": [],
    }
    summary = {
        "profile": "basic",
        "coverage": {"cases": 0, "unique_pages": 0},
        "metrics": {},
        "component_coverage": {
            "text_block": {
                "metrics": {
                    "Edit_dist": {
                        "unexpected_scored_cases": [],
                        "scored_unknown_reference_cases": ["unverified-case"],
                    }
                }
            }
        },
    }
    monkeypatch.setattr(comparison, "_load", lambda *_args: (plan, summary))

    with pytest.raises(ValueError, match="referência desconhecida"):
        comparison.compare(workspace, "base", "candidate", "basic")


def test_comparison_detects_direction_and_percentage_point_tolerance(workspace, dataset_factory):
    dataset_factory()
    evaluated(workspace, "base")
    evaluated(workspace, "candidate", distance=0.05, teds=0.88)
    result = comparison.compare(workspace, "base", "candidate", "basic")
    assert result["quality_regressions"] == ["table/TEDS/ALL"]
    assert result["processing_review"] is True
    assert result["metrics"]["text_block/Edit_dist/ALL"]["gain_points"] == pytest.approx(5)
    assert (
        comparison.compare(workspace, "base", "candidate", "basic", 2.01)["verdict"]
        == "no_regression"
    )


def test_comparison_at_tolerance_boundary(workspace, dataset_factory):
    dataset_factory()
    evaluated(workspace, "base", teds=0.9)
    evaluated(workspace, "candidate", teds=0.895)
    result = comparison.compare(workspace, "base", "candidate", "basic", tolerance=0.5)
    assert result["metrics"]["table/TEDS/ALL"]["gain_points"] == -0.5
    assert result["verdict"] == "no_regression"


def test_dr_comparison_checks_which_formulas_were_scored_as_text(workspace, dataset_factory):
    dataset_factory("drdocbench-dev")
    for name, index in (("base", 0), ("same-cohort", 0), ("different-cohort", 2)):
        artifacts = evaluated(workspace, name, dataset="drdocbench-dev")
        text_path = artifacts / "result/benchmark_text_block_result.json"
        write(
            text_path,
            [
                {
                    "img_id": "document_page_2-2.jpg",
                    "gt_idx": [index],
                    "gt_category_type": "equation_isolated",
                    "pred_category_type": "text_block",
                }
            ],
        )
        execution = read(artifacts / "execution.json")
        execution["artifacts_sha256"][text_path.relative_to(artifacts).as_posix()] = digest(
            text_path
        )
        write(artifacts / "execution.json", execution)
        seal(artifacts / "execution.json")

    assert (
        comparison.compare(workspace, "base", "same-cohort", "basic")["verdict"] == "no_regression"
    )
    with pytest.raises(ValueError, match="fórmulas reclassificadas difere"):
        comparison.compare(workspace, "base", "different-cohort", "basic")


def test_comparison_uses_recorded_source_and_rejects_incompatible_versions(
    workspace, dataset_factory, monkeypatch
):
    from acessilia_benchmark.core import runs

    dataset_factory()
    evaluated(workspace, "base")
    evaluated(workspace, "candidate")

    real_binding = runs.evaluation_binding

    def changed_source(destination, plan, profile, *, source_hashes=None):
        return real_binding(
            destination,
            plan,
            profile,
            source_hashes=source_hashes or {"services/evaluation.py": "different-version"},
        )

    monkeypatch.setattr(comparison, "evaluation_binding", changed_source)
    assert comparison.compare(workspace, "base", "candidate", "basic")["verdict"] == "no_regression"
    evaluated(
        workspace, "new-version", source_hashes={"services/evaluation.py": "different-version"}
    )
    with pytest.raises(ValueError, match="Versões do código de avaliação"):
        comparison.compare(workspace, "base", "new-version", "basic")


@pytest.mark.parametrize("change", ["selection", "tamper", "missing_metric"])
def test_comparison_refuses_incompatible_or_modified_results(workspace, dataset_factory, change):
    dataset_factory()
    evaluated(workspace, "base")
    artifacts = evaluated(
        workspace,
        "candidate",
        limit=1 if change == "selection" else 0,
        teds=None if change == "missing_metric" else 0.9,
    )
    if change == "tamper":
        (artifacts / "summary.json").write_text("{}")
    with pytest.raises(ValueError):
        comparison.compare(workspace, "base", "candidate", "basic")


def test_comparison_cli_returns_failure_for_regression(workspace, dataset_factory, monkeypatch):
    from acessilia_benchmark import cli

    dataset_factory()
    evaluated(workspace, "base")
    evaluated(workspace, "candidate", distance=0.5)
    monkeypatch.setattr(cli.Workspace, "discover", lambda: workspace)
    monkeypatch.setattr(
        sys,
        "argv",
        ["bench", "compare", "base", "candidate", "--profile", "basic", "--fail-on-regression"],
    )
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 1


def test_comparison_cli_can_fail_when_processing_needs_review(
    workspace, dataset_factory, monkeypatch
):
    from acessilia_benchmark import cli

    dataset_factory()
    evaluated(workspace, "base")
    evaluated(workspace, "candidate")
    monkeypatch.setattr(cli.Workspace, "discover", lambda: workspace)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "compare",
            "base",
            "candidate",
            "--profile",
            "basic",
            "--fail-on-processing-review",
        ],
    )
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 1


def test_single_page_submission_includes_isolated_pages_and_exact_format(
    workspace, dataset_factory
):
    dataset_factory("drdocbench-test")
    destination, plan = imported(workspace, "test", "drdocbench-test")
    assert len(plan["cases"]) == 6  # Includes pages 11 and 20 without a following page.
    archive = submit(workspace, "test")
    with zipfile.ZipFile(archive) as stream:
        assert stream.namelist() == ["predictions.jsonl"]
        rows = [json.loads(line) for line in stream.read("predictions.jsonl").splitlines()]
    assert [row["page"] for row in rows] == [2, 3, 9, 10, 11, 20]
    assert set(rows[0]) == {"subject", "document_id", "page", "markdown"}
    assert rows[0]["subject"] == "DOMAIN"
    assert read(destination / "submission/manifest.json")["uploaded"] is False


@pytest.mark.parametrize("kwargs", [{"limit": 1}, {"window_size": 2}])
def test_submission_rejects_samples_and_multipage_windows(workspace, dataset_factory, kwargs):
    dataset_factory("drdocbench-test")
    destination, _ = imported(workspace, "test", "drdocbench-test", **kwargs)
    with pytest.raises(ValueError):
        submit(workspace, "test")
    assert not (destination / "submission").exists()


@pytest.fixture
def partial(workspace, dataset_factory, monkeypatch):
    dataset_factory()
    destination, plan = prepare(workspace, "omnidocbench", "recover", workspace.data, 2, 42)
    monkeypatch.setattr(
        inference,
        "read_toolbox_settings",
        lambda *_: ToolboxSettings(("http://toolbox.test",), ("docling",), "ollama", "private-key"),
    )
    monkeypatch.setattr(
        inference,
        "check_toolbox",
        lambda *_: {"ok": True, "providers": {"docling": {"ok": True}}, "identity": {}},
    )
    monkeypatch.setattr(inference, "resolve_python", lambda *a: (Path(sys.executable), {}))
    monkeypatch.setattr(inference, "git", lambda *a: "commit" if "rev-parse" in a else "")
    calls = []

    def generate(command, log, **kwargs):
        output = Path(command[command.index("--output") + 1])
        calls.append(output.name)
        if len(calls) == 2:
            return ProcessResult(1, 3, False)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("generated", encoding="utf-8")
        return ProcessResult(0, 2, False)

    monkeypatch.setattr(inference, "run_logged", generate)
    with pytest.raises(ValueError, match="incompleta"):
        inference.predict(workspace, "recover", workspace.root, None)
    return destination, plan, calls


def test_resume_retries_only_failed_cases_and_accounts_for_all_time(workspace, partial):
    destination, plan, calls = partial
    inference.predict(workspace, "recover", workspace.root, None, resume=True)
    assert len(calls) == 3

    assert calls[1] == calls[2]
    validate_predictions(destination, plan)
    assert (destination / "attempts/1/inference.json").is_file()
    report = read(destination / "runtime-report/summary.json")
    assert report["runtime"]["total_seconds"] == 7
    inference.predict(workspace, "recover", workspace.root, None, resume=True)
    assert len(calls) == 3


def test_runtime_comparison_accepts_partial_runs_without_claiming_quality(workspace, partial):
    result = comparison.compare(workspace, "recover", "recover", "runtime")
    assert result["verdict"] == "runtime_only"
    assert result["metrics"] == {}
    assert result["runtime"]["base"]["failures"] == 1
    assert result["runtime_deltas"]["total_seconds"] == 0
    assert result["runtime_deltas"]["failures_by_kind"]["process_failed"] == 0


@pytest.mark.parametrize("change", ["prediction", "core", "system", "metadata"])
def test_resume_refuses_changed_successes_or_system(workspace, partial, change, monkeypatch):
    destination, plan, calls = partial
    if change == "core":
        monkeypatch.setattr(inference, "git", lambda *a: "new-commit")
    elif change == "system":
        write(destination / "system.json", {})
    else:
        first = destination / "predictions" / plan["cases"][0]["prediction"]
        (first if change == "prediction" else first.with_suffix(".metadata.json")).write_text(
            "changed"
        )
    with pytest.raises(ValueError):
        inference.predict(workspace, "recover", workspace.root, None, resume=True)
    assert len(calls) == 2


def test_structure_rejects_two_page_input_before_provider_calls(workspace, dataset_factory):
    dataset_factory("drdocbench-dev")
    prepare(workspace, "drdocbench-dev", "two", workspace.data, 1, 42)
    with pytest.raises(ValueError, match="uma página"):
        inference.predict(
            workspace, "two", workspace.root, None, engine="structure", provider="docling"
        )


@pytest.mark.parametrize("legacy", [("base",), ("candidate",), ("base", "candidate")])
def test_quality_rejects_legacy_inference_cache(workspace, dataset_factory, legacy):
    dataset_factory()
    for name in ("base", "candidate"):
        policy = (
            "isolated Core storage; external provider caches follow server configuration"
            if name in legacy
            else ISOLATED_CORE_CACHE
        )
        evaluated(workspace, name, system={"engine": "pipeline", "cache": policy})
    with pytest.raises(ValueError, match="cache do Core.*nova inferência"):
        comparison.compare(workspace, "base", "candidate", "basic")
    prepare(workspace, "omnidocbench", "replay", workspace.data, 0, 42)
    with pytest.raises(ValueError, match="nova inferência"):
        import_predictions(workspace, "replay", workspace.run_dir(legacy[0]) / "predictions", "old")


def test_compare_rejects_resealed_report_with_wrong_engine(workspace, dataset_factory):
    dataset_factory()
    artifacts = evaluated(workspace, "candidate", system={"engine": "structure"})
    summary = read(artifacts / "summary.json")
    summary["system"]["engine"] = "pipeline"
    write(artifacts / "summary.json", summary)
    seal(artifacts / "summary.json")
    execution = read(artifacts / "execution.json")
    execution["artifacts_sha256"]["summary.json"] = digest(artifacts / "summary.json")
    write(artifacts / "execution.json", execution)
    seal(artifacts / "execution.json")
    with pytest.raises(ValueError, match="Sistema do relatório divergente"):
        comparison.compare(workspace, "candidate", "candidate", "basic")


def test_runtime_rejects_changed_system(workspace, partial):
    dst, plan, _ = partial
    write(dst / "system.json", {"engine": "structure"})
    with pytest.raises(ValueError, match="Sistema alterado"):
        inference.summarize_runtime(dst, plan)


def test_quality_accepts_isolated_pipeline_and_structure(workspace, dataset_factory):
    dataset_factory()
    evaluated(workspace, "base", system={"engine": "pipeline", "cache": ISOLATED_CORE_CACHE})
    evaluated(workspace, "candidate", system={"engine": "structure"})
    assert comparison.compare(workspace, "base", "candidate", "basic")["verdict"] == "no_regression"


@pytest.mark.parametrize(
    "marker",
    [
        "plan.json",
        "inference.json",
        "system.json",
        "timings.jsonl",
        "prediction-manifest.json.sha256",
        None,
    ],
)
def test_import_requires_manifest_only_for_recognizable_runs(workspace, dataset_factory, marker):
    dataset_factory()
    dst, plan = prepare(workspace, "omnidocbench", "replay", workspace.data, 0, 42)
    src = workspace.root / "old" / "predictions"
    for case in plan["cases"]:
        path = src / case["prediction"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("external")
    if marker:
        (src.parent / marker).touch()
        with pytest.raises(ValueError, match="prediction-manifest.json"):
            import_predictions(workspace, "replay", src, "old")
        assert not (dst / "predictions").exists()
    else:
        import_predictions(workspace, "replay", src, "external")
        validate_predictions(dst, plan)


@pytest.mark.parametrize("change", ["before", "during", None])
def test_migration_preserves_sealed_predictions(workspace, dataset_factory, monkeypatch, change):
    import shutil

    dataset_factory()
    original, plan = imported(workspace, "old")
    dst, _ = prepare(workspace, "omnidocbench", "new", workspace.data, 0, 42)
    src = original / "predictions"
    if change == "before":
        (src / plan["cases"][0]["prediction"]).write_text("changed")
    if change == "during":
        copy = shutil.copyfile

        def changed_copy(source, target):
            copy(source, target)
            target.write_text("changed")

        monkeypatch.setattr(shutil, "copyfile", changed_copy)
    if change:
        with pytest.raises(ValueError, match="manifesto original|durante a importação"):
            import_predictions(workspace, "new", src, "migration")
        assert not (dst / "predictions").exists()
        assert not (dst / "prediction-manifest.json").exists()
    else:
        import_predictions(workspace, "new", src, "migration")
        assert (
            validate_predictions(dst, plan) == read(original / "prediction-manifest.json")["files"]
        )


@pytest.mark.parametrize(
    "engine,cache,warn",
    [
        ("pipeline", "isolated Core storage", True),
        ("pipeline", None, True),
        (None, None, True),
        ("pipeline", ISOLATED_CORE_CACHE, False),
        ("structure", None, True),
    ],
)
def test_runtime_cache_warning(workspace, partial, engine, cache, warn):
    import shutil

    destination, plan, _ = partial
    other = workspace.run_dir("other")
    shutil.copytree(destination, other)
    write(other / "system.json", {"engine": engine, "cache": cache})
    evidence = read(other / "inference.json")
    evidence["system_sha256"] = digest(other / "system.json")
    write(other / "inference.json", evidence)
    seal(other / "inference.json")
    inference.summarize_runtime(other, plan)
    html = workspace.root / "result.html"
    result = comparison.compare(workspace, "recover", "other", "runtime", html_output=html)
    assert result["verdict"] == "runtime_only"
    assert set(result["cache_warnings"]) == ({"candidate"} if warn else set())
    assert ("Cache do Core legado" in html.read_text()) is (warn and engine != "structure")
    if warn:
        assert result["processing_review"] is True


def test_chained_import_keeps_core_evidence(workspace, dataset_factory):
    dataset_factory()
    evaluated(
        workspace,
        "root",
        system={"engine": "pipeline", "cache": ISOLATED_CORE_CACHE, "commit": "abc"},
    )
    parent = workspace.run_dir("root")
    hashes = []
    for name in ("one", "two"):
        hashes.append(digest(parent / "prediction-manifest.json"))
        dst, _ = prepare(workspace, "omnidocbench", name, workspace.data, 0, 42)
        import_predictions(workspace, name, parent / "predictions", name)
        comparison.require_isolated_core_cache(dst)
        assert read(dst / "prediction-manifest.json")["origin"]["provenance"] == {
            "source": "acessilia",
            "engine": "pipeline",
            "cache": ISOLATED_CORE_CACHE,
            "commit": "abc",
            "manifests": hashes,
            "dataset_sha256": dataset_identity(read(workspace.run_dir("root") / "plan.json")),
        }
        parent = dst


@pytest.mark.parametrize(
    "origin",
    [
        {"kind": "imported", "label": "legacy"},
        {
            "kind": "imported",
            "provenance": {
                "source": "acessilia",
                "engine": "pipeline",
                "cache": "legacy",
                "manifests": ["a" * 64],
            },
        },
        {"kind": "selfcheck", "label": "synthetic"},
    ],
)
def test_migration_rejects_unverified_and_synthetic_origins(workspace, dataset_factory, origin):
    dataset_factory()
    src, plan = imported(workspace, "old")
    freeze_predictions(src, plan, origin)
    dst, _ = prepare(workspace, "omnidocbench", "new", workspace.data, 0, 42)
    with pytest.raises(ValueError, match="proveniência|cache do Core|smoke"):
        import_predictions(workspace, "new", src / "predictions", "migration")
    assert not (dst / "predictions").exists()
    if origin["kind"] == "imported":
        with pytest.raises(ValueError, match="proveniência|cache do Core"):
            comparison.require_isolated_core_cache(src)


@pytest.mark.parametrize("layout", ["renamed", "outgoing", "incoming"])
@pytest.mark.parametrize("kind", ["selfcheck", "legacy", "valid"])
def test_import_checks_both_parents_regardless_of_folder_name(
    workspace, dataset_factory, layout, kind
):
    dataset_factory()
    if kind == "legacy":
        src = evaluated(
            workspace, "original", system={"engine": "pipeline", "cache": "legacy"}
        ).parent
    else:
        src, plan = imported(workspace, "original")
        if kind == "selfcheck":
            freeze_predictions(src, plan, {"kind": "selfcheck"})
    folder = src / "predictions"
    if layout == "renamed":
        folder = folder.rename(src / "markdown")
    elif layout == "outgoing":
        target = folder.rename(workspace.root / "storage")
        folder.symlink_to(target, target_is_directory=True)
    else:
        link = workspace.root / "alias"
        link.symlink_to(folder, target_is_directory=True)
        folder = link
    dst, _ = prepare(workspace, "omnidocbench", "new", workspace.data, 0, 42)
    if kind == "valid":
        import_predictions(workspace, "new", folder, "migration")
        assert read(dst / "prediction-manifest.json")["origin"]["provenance"]["manifests"] == [
            digest(src / "prediction-manifest.json")
        ]
    else:
        with pytest.raises(ValueError, match="smoke|cache do Core"):
            import_predictions(workspace, "new", folder, "migration")
        assert not (dst / "predictions").exists()


def test_import_refuses_conflicting_manifests_across_symlink(workspace, dataset_factory):
    dataset_factory()
    first, _ = imported(workspace, "first")
    second, _ = imported(workspace, "second")
    alias = first / "alias"
    alias.symlink_to(second / "predictions", target_is_directory=True)
    dst, _ = prepare(workspace, "omnidocbench", "new", workspace.data, 0, 42)
    with pytest.raises(ValueError, match="Manifestos de origem conflitantes"):
        import_predictions(workspace, "new", alias, "migration")
    assert not (dst / "predictions").exists()


@pytest.mark.parametrize(
    "change", ["dataset", "revision", "input", "reference", "case", "binding", "missing"]
)
def test_migration_requires_matching_sealed_source_plan(workspace, dataset_factory, change):
    dataset_factory()
    src, plan = imported(workspace, "old")
    dst, _ = prepare(workspace, "omnidocbench", "new", workspace.data, 0, 42)
    if change == "dataset":
        plan["dataset"] = "drdocbench-dev"
    elif change == "revision":
        plan["dataset_revision"] = "previous"
    elif change == "input":
        plan["input_sha256"][plan["cases"][0]["images"][0]] = "0" * 64
    elif change == "reference":
        plan["reference_sha256"][str(src / "ground-truth.json")] = "0" * 64
    elif change == "case":
        a, b = plan["cases"][:2]
        a["prediction"], b["prediction"] = b["prediction"], a["prediction"]
    elif change == "binding":
        plan["seed"] += 1
    if change == "missing":
        (src / "plan.json").unlink()
    else:
        write(src / "plan.json", plan)
        seal(src / "plan.json")
        if change != "binding":
            freeze_predictions(src, plan, read(src / "prediction-manifest.json")["origin"])
    with pytest.raises(ValueError, match="Planos incompatíveis|plano original|Plano original"):
        import_predictions(workspace, "new", src / "predictions", "migration")
    assert not (dst / "predictions").exists()


@pytest.mark.parametrize("writer", ["predict", "import", "manifest"])
def test_only_one_prediction_writer_per_run(workspace, dataset_factory, monkeypatch, writer):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from acessilia_benchmark.core import runs

    dataset_factory()
    dst, plan = prepare(workspace, "omnidocbench", "target", workspace.data, 1, 42)
    source = workspace.root / "external"
    source.mkdir()
    filename = plan["cases"][0]["prediction"]
    (source / filename).write_text("external")
    started, release = Event(), Event()

    def pause():
        started.set()
        assert release.wait(10)

    def predict():
        inference.predict(workspace, "target", workspace.root, None)

    def migrate():
        import_predictions(workspace, "target", source, "migration")

    def paused_predict(*args):
        pause()

    monkeypatch.setattr(inference, "_predict", paused_predict)
    if writer != "predict":
        obj, attr = (
            (runs.shutil, "copyfile") if writer == "import" else (runs, "freeze_predictions")
        )
        original = getattr(obj, attr)

        def paused_write(*args, **kwargs):
            pause()
            return original(*args, **kwargs)

        monkeypatch.setattr(obj, attr, paused_write)
    first, second = (predict, migrate) if writer == "predict" else (migrate, predict)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(first)
        try:
            assert started.wait(10)
            with pytest.raises(ValueError, match="Outra inferência ou importação"):
                second()
        finally:
            release.set()
        future.result()
    if writer == "predict":
        migrate()
    assert (dst / "predictions" / filename).read_text() == "external"
    validate_predictions(dst, plan)


@pytest.mark.parametrize("change", ["markdown", "metadata", "added", "missing"])
def test_freeze_detects_case_changes_before_last_prediction(
    workspace, partial, monkeypatch, change
):
    _, _, calls = partial
    dst, plan = prepare(workspace, "omnidocbench", "concurrent-edit", workspace.data, 2, 42)
    first = dst / "predictions" / plan["cases"][0]["prediction"]
    meta = first.with_suffix(".metadata.json")
    generate = inference.run_logged

    def edit(command, log, **kwargs):
        result = generate(command, log, **kwargs)
        if len(calls) == 3:
            if change in ("metadata", "missing"):
                write(meta, {"original": True})
        elif change == "markdown":
            first.write_text("changed after checkpoint")
        elif change == "missing":
            meta.unlink()
        else:
            write(meta, {"original": False})
        return result

    monkeypatch.setattr(inference, "run_logged", edit)
    with pytest.raises(ValueError, match="Previsão divergente|Metadados de inferência"):
        inference.predict(workspace, "concurrent-edit", workspace.root, None)
    # The runtime report can reject metadata first. Check the seal independently.
    with pytest.raises(ValueError, match="divergente"):
        freeze_predictions(dst, plan, {"kind": "acessilia"})
    assert not (dst / "prediction-manifest.json").exists()


@pytest.mark.parametrize(
    "change", ["markdown", "metadata", "plan", "timings", "missing", "unbound"]
)
def test_validate_and_migrate_reject_resealed_inconsistent_evidence(
    workspace, dataset_factory, change
):
    dataset_factory()
    src = evaluated(
        workspace, "old", system={"engine": "pipeline", "cache": ISOLATED_CORE_CACHE}
    ).parent
    plan = read(src / "plan.json")
    path = src / "prediction-manifest.json"
    manifest = read(path)
    filename = plan["cases"][0]["prediction"]
    if change in {"timings", "missing", "unbound"}:
        timing = src / "timings.jsonl"
        if change == "timings":
            rows = read(src / "inference.json")["cases"]
            rows[0]["seconds"] = 0.01
            timing.write_text("".join(json.dumps(row) + "\n" for row in rows))
            manifest["evidence"][timing.name] = digest(timing)
        else:
            del manifest["evidence"][timing.name]
            if change == "missing":
                timing.unlink()
        if change != "unbound":
            with pytest.raises(ValueError, match="timings.jsonl"):
                freeze_predictions(src, plan, {"kind": "acessilia"})
    elif change == "plan":
        evidence = read(src / "inference.json")
        evidence["plan_sha256"] = "0" * 64
        write(src / "inference.json", evidence)
        seal(src / "inference.json")
        manifest["evidence"]["inference.json"] = digest(src / "inference.json")
    else:
        key = "files"
        if change == "metadata":
            key = "metadata"
            filename = Path(filename).with_suffix(".metadata.json").as_posix()
        target = src / "predictions" / filename
        target.write_text("changed")
        manifest[key][filename] = digest(target)
    write(path, manifest)
    seal(path)
    with pytest.raises(ValueError, match="divergente|outro plano"):
        validate_predictions(src, plan)
    dst, _ = prepare(workspace, "omnidocbench", "new", workspace.data, 0, 42)
    with pytest.raises(ValueError, match="divergente|outro plano"):
        import_predictions(workspace, "new", src / "predictions", "migration")
    assert not (dst / "predictions").exists()


@pytest.mark.parametrize("core", [False, True])
@pytest.mark.parametrize("change", ["legacy", "other_revision"])
def test_chain_requires_original_dataset_identity(workspace, dataset_factory, core, change):
    dataset_factory()
    if core:
        evaluated(workspace, "root", system={"engine": "pipeline", "cache": ISOLATED_CORE_CACHE})
    else:
        imported(workspace, "root")
    mid, plan = prepare(workspace, "omnidocbench", "mid", workspace.data, 0, 42)
    import_predictions(workspace, "mid", workspace.run_dir("root") / "predictions", "migration")
    origin = read(mid / "prediction-manifest.json")["origin"]
    if change == "legacy":
        del origin["provenance"]["dataset_sha256"]
    else:
        origin["provenance"]["dataset_sha256"] = dataset_identity(
            dict(plan, dataset_revision="old")
        )
    freeze_predictions(mid, plan, origin)
    with pytest.raises(ValueError, match="proveniência verificável do dataset"):
        comparison.require_isolated_core_cache(mid)
    dst, _ = prepare(workspace, "omnidocbench", "new", workspace.data, 0, 42)
    with pytest.raises(ValueError, match="proveniência verificável do dataset"):
        import_predictions(workspace, "new", mid / "predictions", "migration")
    assert not (dst / "predictions").exists()


@pytest.mark.parametrize("metadata", [False, True])
def test_import_rechecks_published_files_before_sealing(
    workspace, dataset_factory, monkeypatch, metadata
):
    dataset_factory()
    evaluated(workspace, "root", system={"engine": "pipeline", "cache": ISOLATED_CORE_CACHE})
    dst, plan = prepare(workspace, "omnidocbench", "new", workspace.data, 0, 42)
    rename = Path.rename

    def edit_after_publish(path, target):
        result = rename(path, target)
        if result == dst / "predictions":
            file = result / plan["cases"][0]["prediction"]
            if metadata:
                file = file.with_suffix(".metadata.json")
            file.write_text("changed")
        return result

    monkeypatch.setattr(Path, "rename", edit_after_publish)
    with pytest.raises(ValueError, match="alteradas durante a publicação"):
        import_predictions(workspace, "new", workspace.run_dir("root") / "predictions", "migration")
    assert not (dst / "prediction-manifest.json").exists()
    assert not (dst / "prediction-manifest.json.sha256").exists()


@pytest.mark.parametrize(
    "policies,hits,warnings",
    [
        ((True, True), (False, False), set()),
        ((False, False), (False, False), {"base", "candidate"}),
        ((True, True), (False, True), {"candidate"}),
        ((True, True), (None, False), {"candidate"}),
        ((True, False), (False, False), {"candidate"}),
        ((None, None), (False, False), {"candidate"}),
    ],
)
def test_structure_runtime_cache_gate(workspace, partial, monkeypatch, policies, hits, warnings):
    from acessilia_benchmark import cli

    for name, requested, responses in [
        ("base", (True, True), (False, False)),
        ("candidate", policies, hits),
    ]:
        prepare(workspace, "omnidocbench", name, workspace.data, 2, 42)
        observations = iter(zip(requested, responses, strict=True))

        def generate(command, log, observations=observations, **kwargs):
            policy, hit = next(observations)
            target = Path(command[command.index("--output") + 1])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("generated")
            write(
                target.with_suffix(".metadata.json"),
                {
                    "technical_warnings": [],
                    "processing_diagnostics": {"pddl_formula_diagnostics": {}},
                    "structure_execution": {
                        "requested_use_remote_cache": policy,
                        "provenance": {"cache_hit": hit},
                    },
                },
            )
            return ProcessResult(0, 2, False)

        monkeypatch.setattr(inference, "run_logged", generate)
        inference.predict(
            workspace, name, workspace.root, None, engine="structure", provider="docling"
        )
    html = workspace.root / "compare.html"
    result = comparison.compare(workspace, "base", "candidate", "runtime", html_output=html)
    assert result["runtime"]["candidate"]["remote_cache"] == {
        "requested_use_remote_cache": policies[0] if policies[0] == policies[1] else None,
        "mixed_policy": policies[0] != policies[1],
        "hits": hits.count(True),
        "misses": hits.count(False),
        "unknown": hits.count(None),
    }
    assert set(result["cache_warnings"]) == warnings
    assert result["processing_review"] is bool(warnings)
    assert ("Cache remoto de structure" in html.read_text()) is bool(warnings)
    monkeypatch.setattr(cli.Workspace, "discover", lambda: workspace)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "compare",
            "base",
            "candidate",
            "--profile",
            "runtime",
            "--fail-on-processing-review",
        ],
    )
    if warnings:
        with pytest.raises(SystemExit) as exit_info:
            cli.main()
        assert exit_info.value.code == 1
    else:
        cli.main()


def _write_structure_prediction(command):
    target = Path(command[command.index("--output") + 1])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("generated")
    write(
        target.with_suffix(".metadata.json"),
        {
            "technical_warnings": [],
            "processing_diagnostics": {"pddl_formula_diagnostics": {}},
            "structure_execution": {
                "requested_use_remote_cache": True,
                "provenance": {"cache_hit": False},
            },
        },
    )


@pytest.mark.parametrize("mode", ["timeout", "keyboard-interrupt", "hard-stop"])
def test_structure_resume_warns_for_attempt_without_cache_evidence(
    workspace, partial, monkeypatch, mode
):
    interrupt = mode != "timeout"
    pending = {}
    outcomes = iter([ProcessResult(124, 10, True), ProcessResult(0, 2, False)])

    def generate(command, log, **kwargs):
        result = next(outcomes)
        if result.timed_out and interrupt:
            kwargs["on_started"]()
            kwargs["timing"].seconds = result.seconds
            for name in ("inference.json", "inference.json.sha256", "timings.jsonl"):
                pending[name] = (dst / name).read_bytes()
            assert json.loads(pending["inference.json"])["cases"][0]["status"] == "running"
            raise KeyboardInterrupt
        if not result.timed_out:
            _write_structure_prediction(command)
        return result

    monkeypatch.setattr(inference, "run_logged", generate)
    dst, _ = prepare(workspace, "omnidocbench", "retry", workspace.data, 1, 42)
    args = dict(engine="structure", provider="docling")
    with pytest.raises(
        KeyboardInterrupt if interrupt else ValueError, match=None if interrupt else "incompleta"
    ):
        inference.predict(workspace, "retry", workspace.root, None, **args)
    if interrupt:
        partial_report = read(dst / "runtime-report/summary.json")["runtime"]
        assert partial_report["remote_cache"]["unknown"] == 1
        assert partial_report["total_seconds"] == 10
    if mode == "hard-stop":
        # Restore the sealed checkpoint as if the process could not run finally.
        for name, content in pending.items():
            (dst / name).write_bytes(content)
    inference.predict(workspace, "retry", workspace.root, None, resume=True, **args)
    report = dst / "runtime-report/summary.json"
    summary = read(report)
    assert summary["runtime"]["inference_calls"] == 2
    assert summary["runtime"]["failed_calls"] == 1
    assert summary["runtime"]["total_seconds"] == (2 if mode == "hard-stop" else 12)
    if interrupt:
        assert summary["runtime"]["failures_by_kind"]["process_failed"] == 1
    cache = summary["runtime"]["remote_cache"]
    assert cache["misses"] == cache["unknown"] == 1
    # A sealed report from before retry accounting should still warn.
    cache["unknown"] = 0
    write(report, summary)
    seal(report)
    result = comparison.compare(workspace, "retry", "retry", "runtime")
    assert set(result["cache_warnings"]) == {"base", "candidate"}
    assert result["runtime"]["candidate"]["remote_cache"]["unknown"] == 1


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("stage", ["log", "missing-executable"])
def test_prelaunch_failure_preserves_prior_attempts(workspace, partial, monkeypatch, retry, stage):
    dst, _ = prepare(workspace, "omnidocbench", "prelaunch", workspace.data, 1, 42)
    args = dict(engine="structure", provider="docling")
    calls = []

    def generate(command, log, **kwargs):
        calls.append(command)
        if retry and len(calls) == 1:
            return ProcessResult(124, 10, True)
        _write_structure_prediction(command)
        return ProcessResult(0, 2)

    monkeypatch.setattr(inference, "run_logged", generate)
    if retry:
        with pytest.raises(ValueError, match="incompleta"):
            inference.predict(workspace, "prelaunch", workspace.root, None, **args)
    prior = read(dst / "inference.json")["cases"] if retry else []

    original_open = Path.open

    def interrupt_log(path, *args, **kwargs):
        if path.suffix == ".log" and dst in path.parents:
            raise KeyboardInterrupt
        return original_open(path, *args, **kwargs)

    def missing_executable(command, log, **kwargs):
        return run_logged([str(dst / "absent")], log, **kwargs)

    with monkeypatch.context() as patch:
        if stage == "log":
            patch.setattr(Path, "open", interrupt_log)
            patch.setattr(inference, "run_logged", run_logged)
        else:
            patch.setattr(inference, "run_logged", missing_executable)
        with pytest.raises(
            FileNotFoundError if stage == "missing-executable" else KeyboardInterrupt
        ):
            inference.predict(workspace, "prelaunch", workspace.root, None, resume=retry, **args)
    assert read(dst / "inference.json")["cases"] == prior
    inference.predict(workspace, "prelaunch", workspace.root, None, resume=True, **args)
    result = comparison.compare(workspace, "prelaunch", "prelaunch", "runtime")
    runtime = result["runtime"]["candidate"]
    assert runtime["inference_calls"] == len(calls) == 1 + int(retry)
    assert runtime["failed_calls"] == runtime["remote_cache"]["unknown"] == int(retry)
    assert runtime["total_seconds"] == (12 if retry else 2)
    assert bool(result["cache_warnings"]) is retry


@pytest.mark.parametrize("suffix", [".md", ".metadata.json"])
def test_interrupt_during_finalization_keeps_subprocess_seconds(
    workspace, partial, monkeypatch, suffix
):
    dst, _ = prepare(workspace, "omnidocbench", "finalize", workspace.data, 1, 42)
    args = dict(engine="structure", provider="docling")
    durations = iter([10, 2])

    def generate(command, log, **kwargs):
        _write_structure_prediction(command)
        return ProcessResult(0, next(durations))

    def interrupt_hash(path):
        if path.name.endswith(suffix) and dst / "predictions" in path.parents:
            raise KeyboardInterrupt
        return digest(path)

    monkeypatch.setattr(inference, "run_logged", generate)
    with monkeypatch.context() as patch:
        patch.setattr(inference, "digest", interrupt_hash)
        with pytest.raises(KeyboardInterrupt):
            inference.predict(workspace, "finalize", workspace.root, None, **args)
    row = read(dst / "inference.json")["cases"][0]
    assert row["status"] == "failed"
    assert row["seconds"] == 10
    assert row["prediction_sha256"] is row["metadata_sha256"] is None
    inference.predict(workspace, "finalize", workspace.root, None, resume=True, **args)
    result = comparison.compare(workspace, "finalize", "finalize", "runtime")
    runtime = result["runtime"]["candidate"]
    assert runtime["total_seconds"] == 12
    assert runtime["inference_calls"] == 2
    assert runtime["failed_calls"] == runtime["remote_cache"]["unknown"] == 1
    assert result["processing_review"] and result["cache_warnings"]


@pytest.mark.parametrize("event_at_interrupt", ["constructor", "line", "return"])
def test_interrupt_before_or_after_receipt_counts_only_confirmed_launches(
    workspace, partial, monkeypatch, event_at_interrupt
):
    prepare(workspace, "omnidocbench", "launch", workspace.data, 1, 42)
    args = dict(engine="structure", provider="docling")
    children = []
    durations = []

    def trace(frame, event, arg):
        if event_at_interrupt == "constructor":
            if frame.f_code is subprocess.Popen.__init__.__code__ and event == "return":
                child = frame.f_locals["self"]
                if child.pid is not None:
                    children.append(child)
                    if len(children) == 1:
                        os.kill(os.getpid(), signal.SIGINT)
        elif frame.f_code is run_logged.__code__ and event == event_at_interrupt:
            child = frame.f_locals.get("process")
            if child is not None and child not in children:
                children.append(child)
                if event == "return":
                    durations.append(arg.seconds)
                if len(children) == 1:
                    raise KeyboardInterrupt
        return trace

    def generate(command, log, **kwargs):
        if children:
            _write_structure_prediction(command)
        script = "pass" if children else "import time; time.sleep(0.2)"
        return run_logged([sys.executable, "-c", script], log, **kwargs)

    monkeypatch.setattr(inference, "run_logged", generate)
    handler = signal.getsignal(signal.SIGINT)
    previous_trace = sys.gettrace()
    try:
        with pytest.raises(KeyboardInterrupt):
            sys.settrace(trace)
            inference.predict(workspace, "launch", workspace.root, None, **args)
        assert signal.getsignal(signal.SIGINT) is handler
        assert children[0].returncode is not None
        sys.settrace(trace)
        inference.predict(workspace, "launch", workspace.root, None, resume=True, **args)
    finally:
        sys.settrace(previous_trace)
        for child in children:
            child.wait(timeout=5)

    result = comparison.compare(workspace, "launch", "launch", "runtime")
    runtime = result["runtime"]["candidate"]
    confirmed_before_interrupt = event_at_interrupt == "return"
    assert len(children) == 2
    assert runtime["inference_calls"] == 1 + int(confirmed_before_interrupt)
    if durations:
        assert runtime["total_seconds"] == sum(durations)
    failures = int(confirmed_before_interrupt)
    assert runtime["failed_calls"] == runtime["remote_cache"]["unknown"] == failures
    assert bool(result["processing_review"]) is bool(result["cache_warnings"]) is bool(failures)


@pytest.mark.parametrize("stage", ["killpg", "wait"])
def test_interrupt_during_timeout_cleanup_keeps_attempt(workspace, partial, monkeypatch, stage):
    dst, _ = prepare(workspace, "omnidocbench", "cleanup", workspace.data, 1, 42)
    args = dict(engine="structure", provider="docling")
    wait = subprocess.Popen.wait
    interrupted = []

    killpg = os.killpg
    launched = []

    def interrupt_killpg(pid, sig):
        if stage == "killpg" and not interrupted:
            interrupted.append(launched[0])
            raise KeyboardInterrupt
        return killpg(pid, sig)

    def interrupt_cleanup(child, timeout=None):
        if timeout is not None:
            launched.append(child)
        if stage == "wait" and timeout is None and not interrupted:
            interrupted.append(child)
            raise KeyboardInterrupt
        return wait(child, timeout=timeout)

    def generate(command, log, **kwargs):
        if not interrupted:
            # Allow the launcher to confirm exec before interrupting cleanup.
            kwargs["timeout"] = 0.4
            return run_logged([sys.executable, "-c", "import time; time.sleep(5)"], log, **kwargs)
        _write_structure_prediction(command)
        return ProcessResult(0, 2)

    monkeypatch.setattr(inference, "run_logged", generate)
    with monkeypatch.context() as patch:
        # Force the direct fallback so the caller performs group cleanup.
        launcher = processes._RECEIPT_LAUNCHER.replace("if not can_supervise():", "if True:")
        patch.setattr(processes, "_RECEIPT_LAUNCHER", launcher)
        patch.setattr(os, "killpg", interrupt_killpg)
        patch.setattr(subprocess.Popen, "wait", interrupt_cleanup)
        if stage == "killpg":
            kill_and_wait = processes._kill_and_wait

            def record_cleanup(child, *args, **kwargs):
                launched.append(child)
                return kill_and_wait(child, *args, **kwargs)

            patch.setattr(processes, "_kill_and_wait", record_cleanup)
        with pytest.raises(KeyboardInterrupt):
            inference.predict(workspace, "cleanup", workspace.root, None, **args)
    try:
        row = read(dst / "inference.json")["cases"][0]
        assert row["seconds"] > 0
        assert interrupted[0].returncode is not None
    finally:
        if interrupted[0].poll() is None:
            interrupted[0].kill()
        interrupted[0].wait(timeout=5)
    inference.predict(workspace, "cleanup", workspace.root, None, resume=True, **args)
    result = comparison.compare(workspace, "cleanup", "cleanup", "runtime")
    runtime = result["runtime"]["candidate"]
    assert runtime["inference_calls"] == 2
    assert runtime["failed_calls"] == runtime["remote_cache"]["unknown"] == 1
    assert runtime["total_seconds"] == row["seconds"] + 2
    assert result["processing_review"] and result["cache_warnings"]


def test_interrupt_while_committing_retry_does_not_double_count(workspace, partial, monkeypatch):
    dst, _ = prepare(workspace, "omnidocbench", "commit-retry", workspace.data, 1, 42)
    args = dict(engine="structure", provider="docling")
    outcomes = iter([ProcessResult(124, 10, True), ProcessResult(0, 3), ProcessResult(0, 2)])

    def generate(command, log, **kwargs):
        result = next(outcomes)
        kwargs["on_started"]()
        kwargs["timing"].seconds = result.seconds
        kwargs["timing"].timed_out = result.timed_out
        if not result.timed_out:
            _write_structure_prediction(command)
        return result

    def interrupt_commit(frame, event, arg):
        if frame.f_code is inference._predict.__code__ and event == "line":
            row = frame.f_locals.get("row", {})
            if row.get("status") == "running" and row["seconds"] == 13:
                raise KeyboardInterrupt
        return interrupt_commit

    monkeypatch.setattr(inference, "run_logged", generate)
    with pytest.raises(ValueError, match="incompleta"):
        inference.predict(workspace, "commit-retry", workspace.root, None, **args)
    previous_trace = sys.gettrace()
    try:
        with pytest.raises(KeyboardInterrupt):
            sys.settrace(interrupt_commit)
            inference.predict(workspace, "commit-retry", workspace.root, None, resume=True, **args)
    finally:
        sys.settrace(previous_trace)
    row = read(dst / "inference.json")["cases"][0]
    assert row["seconds"] == 13
    assert row["failed_attempts"] == row["attempts"] == 2
    inference.predict(workspace, "commit-retry", workspace.root, None, resume=True, **args)
    runtime = read(dst / "runtime-report/summary.json")["runtime"]
    assert runtime["total_seconds"] == 15
    assert runtime["inference_calls"] == 3
    assert runtime["failed_calls"] == runtime["remote_cache"]["unknown"] == 2


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("launched", [False, True])
def test_sigkill_counts_only_confirmed_launches(workspace, partial, monkeypatch, retry, launched):
    dst, _ = prepare(workspace, "omnidocbench", "sigkill", workspace.data, 1, 42)
    args = dict(engine="structure", provider="docling")

    def predict(resume):
        inference.predict(workspace, "sigkill", workspace.root, None, resume=resume, **args)

    if retry:
        monkeypatch.setattr(inference, "run_logged", lambda *a, **kw: ProcessResult(124, 10, True))
        with pytest.raises(ValueError, match="incompleta"):
            predict(False)

    def stop(command, log, **kwargs):
        if launched:
            run_logged([sys.executable, "-c", "pass"], log, **kwargs)
        os.kill(os.getpid(), signal.SIGKILL)

    monkeypatch.setattr(inference, "run_logged", stop)
    worker = multiprocessing.get_context("fork").Process(target=predict, args=(retry,))
    worker.start()
    worker.join(timeout=10)
    if worker.is_alive():
        worker.kill()
        worker.join()
        pytest.fail("Inference worker did not reach the interruption point")
    assert worker.exitcode == -signal.SIGKILL

    def finish(command, log, **kwargs):
        _write_structure_prediction(command)
        return ProcessResult(0, 2)

    monkeypatch.setattr(inference, "run_logged", finish)
    predict(True)
    result = comparison.compare(workspace, "sigkill", "sigkill", "runtime")
    runtime = result["runtime"]["candidate"]
    failures = int(retry) + int(launched)
    assert runtime["inference_calls"] == 1 + failures
    assert runtime["failed_calls"] == runtime["remote_cache"]["unknown"] == failures
    assert runtime["total_seconds"] == (12 if retry else 2)
    assert bool(result["cache_warnings"]) == bool(failures)
    assert result["processing_review"] == bool(failures)


@pytest.mark.parametrize("retry", [False, True])
def test_interrupt_during_confirmed_launch_checkpoint(workspace, partial, monkeypatch, retry):
    dst, _ = prepare(workspace, "omnidocbench", "confirmed", workspace.data, 1, 42)
    args = dict(engine="structure", provider="docling")

    def predict(resume):
        inference.predict(workspace, "confirmed", workspace.root, None, resume=resume, **args)

    if retry:
        monkeypatch.setattr(inference, "run_logged", lambda *a, **kw: ProcessResult(124, 10, True))
        with pytest.raises(ValueError, match="incompleta"):
            predict(False)

    running_checkpoints = []

    def interrupt_checkpoint(path):
        seal(path)
        if any(row["status"] == "running" for row in read(path)["cases"]):
            running_checkpoints.append(None)
            # The first running snapshot is the pre-Popen intent. Interrupt
            # the second snapshot, which follows the launch receipt and ACK.
            if len(running_checkpoints) % 2 == 0:
                raise KeyboardInterrupt

    def launch(command, log, **kwargs):
        return run_logged([sys.executable, "-c", "pass"], log, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(inference, "seal", interrupt_checkpoint)
        patch.setattr(inference, "run_logged", launch)
        with pytest.raises(KeyboardInterrupt):
            predict(retry)
    row = read(dst / "inference.json")["cases"][0]
    assert row["status"] == "failed"
    assert row["failed_attempts"] == row["attempts"] == 1 + int(retry)
    assert row["seconds"] >= (10 if retry else 0)


@pytest.mark.parametrize("overruns", [True, False])
def test_slow_checkpoint_does_not_extend_process_deadline(
    workspace, partial, monkeypatch, overruns
):
    dst, _ = prepare(workspace, "omnidocbench", "deadline", workspace.data, 1, 42)
    marker = dst / "child-finished"
    timeout = 0.2 if overruns else 1.0
    delay = 0.5 if overruns else 0
    checkpoint_duration = timeout + 0.6
    observed = []
    running_checkpoints = []

    def slow_seal(path):
        if any(row["status"] == "running" for row in read(path)["cases"]):
            running_checkpoints.append(None)
            # Skip the pre-launch intent and delay the post-ACK checkpoint.
            if len(running_checkpoints) % 2 == 0:
                time.sleep(checkpoint_duration)
                observed.append(marker.exists())
        seal(path)

    def generate(command, log, **kwargs):
        _write_structure_prediction(command)
        script = "import pathlib, sys, time; time.sleep(float(sys.argv[1])); pathlib.Path(sys.argv[2]).touch()"
        return run_logged([sys.executable, "-c", script, str(delay), str(marker)], log, **kwargs)

    monkeypatch.setattr(inference, "seal", slow_seal)
    monkeypatch.setattr(inference, "run_logged", generate)
    args = dict(engine="structure", provider="docling", timeout=timeout)
    if overruns:
        with pytest.raises(ValueError, match="incompleta"):
            inference.predict(workspace, "deadline", workspace.root, None, **args)
    else:
        inference.predict(workspace, "deadline", workspace.root, None, **args)
    assert observed == [not overruns]
    assert marker.exists() is not overruns
    row = read(dst / "inference.json")["cases"][0]
    assert row["status"] == ("timeout" if overruns else "ok")
    assert row["seconds"] < checkpoint_duration
    assert row["attempts"] == 1
    assert row["failed_attempts"] == int(overruns)
    if overruns:
        assert row["failure_kind"] == "benchmark_timeout"
        assert not (dst / "prediction-manifest.json").exists()
