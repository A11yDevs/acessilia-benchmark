import json
import sys
import time
from pathlib import Path

import fitz
import pytest
from PIL import Image

from acessilia_benchmark.adapters.acessilia import pack_images
from acessilia_benchmark.core.runs import ISOLATED_CORE_CACHE, prepare
from acessilia_benchmark.core.scoring import compute_overall
from acessilia_benchmark.io import digest, read, seal, write
from acessilia_benchmark.processes import run_logged
from acessilia_benchmark.reporting import (
    _case_quality_summary,
    _failure_counts,
    _reference_applicability,
    normalize_numbers,
    processing_assessment,
    summarize,
    summarize_runtime,
)
from acessilia_benchmark.services.comparison import compare
from acessilia_benchmark.services.doctor import interpreter_info, resolve_python
from acessilia_benchmark.services.evaluation import (
    config_for,
    evaluate,
    validate_cdm,
    validate_metrics,
)


def test_virtual_environment_symlink_is_not_resolved(tmp_path, monkeypatch):
    candidate = tmp_path / ".venv/bin/python"
    candidate.parent.mkdir(parents=True)
    candidate.symlink_to(sys.executable)
    monkeypatch.setattr(
        "acessilia_benchmark.services.doctor.interpreter_info",
        lambda *_: {
            "modules": {
                name: True
                for name in ("agno", "fitz", "PIL", "fastapi", "docstruct", "acessilia_sdk")
            }
        },
    )
    selected, _ = resolve_python(tmp_path, candidate)
    assert selected == candidate
    assert selected != candidate.resolve()


def test_interpreter_probe_keeps_real_venv_prefix(tmp_path):
    info = interpreter_info(Path(sys.executable), tmp_path)
    assert info["prefix"] == sys.prefix


def test_empty_core_environment_has_actionable_error(tmp_path):
    with pytest.raises(ValueError, match="Informe --python"):
        resolve_python(tmp_path, tmp_path / "missing/bin/python")


def test_timeout_stops_descendant_process(tmp_path):
    pid_file = tmp_path / "child.pid"
    child = "import time; time.sleep(30)"
    parent = (
        "import subprocess,sys,time; from pathlib import Path; "
        f"p=subprocess.Popen([sys.executable,'-c',{child!r}]); "
        f"Path({str(pid_file)!r}).write_text(str(p.pid)); time.sleep(30)"
    )
    result = run_logged([sys.executable, "-c", parent], tmp_path / "process.log", timeout=0.5)
    assert result.timed_out
    assert result.seconds < 5
    pid = int(pid_file.read_text())
    status = Path(f"/proc/{pid}/stat")
    for _ in range(20):
        try:
            if status.read_text().split()[2] == "Z":
                break
        except (FileNotFoundError, ProcessLookupError):
            break
        time.sleep(0.02)
    else:
        pytest.fail("Descendant remained running after timeout")


def test_pdf_embeds_original_jpeg_streams_without_recompression(tmp_path):
    images = [tmp_path / "first.jpg", tmp_path / "second.jpg"]
    for path, color in zip(images, ("red", "blue"), strict=True):
        with Image.new("RGB", (30, 40), color) as image:
            image.save(path, quality=92)
    target = tmp_path / "window.pdf"
    pack_images(images, target)
    with fitz.open(target) as document:
        assert len(document) == 2
        for page, original in zip(document, images, strict=True):
            xref = page.get_images()[0][0]
            assert document.extract_image(xref)["image"] == original.read_bytes()


def test_basic_and_full_metrics_are_explicit():
    plan = {"dataset": "omnidocbench"}
    basic = config_for(Path("/tmp/round"), plan, "basic")
    full = config_for(Path("/tmp/round"), plan, "full")
    assert basic["end2end_eval"]["metrics"]["display_formula"]["metric"] == ["Edit_dist"]
    assert full["end2end_eval"]["metrics"]["display_formula"]["metric"] == ["Edit_dist", "CDM"]


def test_missing_official_component_is_not_success(tmp_path):
    with pytest.raises(ValueError, match="incompletas"):
        validate_metrics(tmp_path, {})


def test_non_finite_metrics_are_null_not_zero():
    assert normalize_numbers({"a": float("nan"), "b": "NaN", "c": [float("inf"), 0.0]}) == {
        "a": None,
        "b": None,
        "c": [None, 0.0],
    }


def test_processing_diagnostics_are_reported_without_assuming_success(tmp_path):
    plan = {"cases": [{"id": "a", "prediction": "a.md"}, {"id": "b", "prediction": "b.md"}]}
    write(
        tmp_path / "predictions/a.metadata.json",
        {
            "technical_warnings": [],
            "processing_diagnostics": {
                "pddl_visual_failures": {"pictures": {"provider": 1}},
                "pddl_extraction_degraded": True,
                "pddl_extraction_failures": {"mineru": "TimeoutError"},
            },
        },
    )
    write(tmp_path / "predictions/b.metadata.json", {"technical_warnings": None})
    result = processing_assessment(tmp_path, plan, "acessilia")
    assert result["status"] == "unknown"
    assert result["cases"][0]["status"] == "reported_warnings"
    assert result["cases"][0]["signals"] == [
        "visual_failures",
        "extraction_degraded",
    ]
    assert result["cases"][1]["status"] == "unknown"
    assert processing_assessment(tmp_path, plan, "imported")["status"] == "not_available"


def _write_report_evidence(destination, plan, *, reported_seconds=1):
    write(destination / "system.json", {"engine": "pipeline", "cache": ISOLATED_CORE_CACHE})
    row = {
        "id": plan["cases"][0]["id"],
        "status": "ok",
        "seconds": 1,
        "pages": plan["unique_pages"],
    }
    evidence = destination / "inference.json"
    write(evidence, {"cases": [row], "system_sha256": digest(destination / "system.json")})
    seal(evidence)
    timings = destination / "timings.jsonl"
    timings.write_text(json.dumps({**row, "seconds": reported_seconds}) + "\n")
    write(
        destination / "prediction-manifest.json",
        {
            "origin": {"kind": "acessilia"},
            "evidence": {p.name: digest(p) for p in (evidence, timings)},
        },
    )


@pytest.mark.parametrize("profile", ["basic", "full"])
def test_quality_summary_rejects_changed_system(tmp_path, profile):
    plan = {
        "fixture": False,
        "dataset": "omnidocbench",
        "cases": [{"id": "a", "prediction": "a.md"}],
        "unique_pages": 1,
    }
    _write_report_evidence(tmp_path, plan)
    write(tmp_path / "system.json", {"engine": "structure"})
    with pytest.raises(ValueError, match="Sistema alterado"):
        summarize(tmp_path, plan, tmp_path, {}, profile)
    assert not (tmp_path / "summary.json").exists()


def test_formula_pages_require_core_formula_diagnostics_to_claim_clean_processing(tmp_path):
    plan = {
        "fixture": False,
        "cases": [
            {
                "id": "document-page-9-10",
                "prediction": "document_page_9-10.md",
                "images": ["/fixtures/page_9.jpg", "/fixtures/page_10.jpg"],
            }
        ],
        "unique_pages": 1,
        "dataset": "omnidocbench",
        "dataset_revision": "revision",
        "evaluator": {"commit": "commit"},
    }
    _write_report_evidence(tmp_path, plan)
    write(
        tmp_path / "predictions/document_page_9-10.metadata.json",
        {
            "technical_warnings": [],
            "processing_diagnostics": {"pddl_formula_diagnostics": None},
        },
    )
    write(
        tmp_path / "result/sample_display_formula_result.json",
        [{"img_id": "book_document_page_9.png", "gt": "x^2", "pred": "x^2"}],
    )
    summarize(tmp_path, plan, tmp_path, {}, "basic")
    processing = read(tmp_path / "summary.json")["processing"]
    assert processing["status"] == "unknown"
    assert processing["cases"][0]["status"] == "unknown"
    assert processing["cases"][0]["signals"] == ["formula_diagnostics_unavailable"]


def test_missing_formula_diagnostics_remain_unknown_even_with_warnings(tmp_path):
    plan = {
        "cases": [
            {
                "id": "page-9",
                "prediction": "page_9.md",
                "images": ["/fixtures/page_9.jpg"],
            },
            {"id": "page-10", "prediction": "page_10.md", "images": ["/fixtures/page_10.jpg"]},
        ],
    }
    write(
        tmp_path / "predictions/page_9.metadata.json",
        {
            "technical_warnings": ["falha visual reportada"],
            "processing_diagnostics": {"pddl_formula_diagnostics": None},
        },
    )
    write(
        tmp_path / "predictions/page_10.metadata.json",
        {"technical_warnings": ["aviso reportado"], "processing_diagnostics": {}},
    )
    result = processing_assessment(tmp_path, plan, "acessilia", formula_page_stems={"page_9"})
    assert result["cases"][0]["status"] == "unknown"
    assert result["cases"][1]["status"] == "reported_warnings"
    assert result["status"] == "unknown"


def test_runtime_failure_categories_count_all_attempts_and_read_legacy_rows():
    assert _failure_counts(
        [
            {
                "status": "ok",
                "failure_kinds": {"provider_timeout": 1, "provider_unavailable": 2},
            },
            {"status": "timeout"},
            {"status": "failed"},
        ]
    ) == {
        "benchmark_timeout": 1,
        "provider_timeout": 1,
        "provider_unavailable": 2,
        "process_failed": 1,
    }


@pytest.mark.parametrize("dataset", ["omnidocbench", "drdocbench-dev", "drdocbench-test"])
@pytest.mark.parametrize("diagnostics", [None, {"attempted": 1, "recognized": 1}])
def test_runtime_formula_review_before_evaluation(
    workspace, dataset_factory, dataset, diagnostics, monkeypatch
):
    from acessilia_benchmark import cli

    dataset_factory(dataset)
    destination, plan = prepare(workspace, dataset, "runtime", workspace.data, 0, 42)
    if dataset == "drdocbench-dev":
        reference = Path(plan["cases"][0]["references"][-1])
        pages = read(reference)
        pages[0]["layout_dets"].append({"category_type": "equation_isolated", "latex": "x^2"})
        write(reference, pages)
        plan["reference_sha256"][str(reference)] = digest(reference)
        write(destination / "plan.json", plan)
        seal(destination / "plan.json")
    rows = []
    for case in plan["cases"]:
        metadata = (
            destination / "predictions" / Path(case["prediction"]).with_suffix(".metadata.json")
        )
        write(
            metadata,
            {
                "technical_warnings": [],
                "processing_diagnostics": {"pddl_formula_diagnostics": diagnostics},
            },
        )
        rows.append(
            {
                "id": case["id"],
                "status": "ok",
                "pages": len(case["images"]),
                "seconds": 1,
                "metadata_sha256": digest(metadata),
            }
        )
    write(destination / "system.json", {"engine": "pipeline", "cache": ISOLATED_CORE_CACHE})
    write(
        destination / "inference.json",
        {
            "status": "ok",
            "plan_sha256": digest(destination / "plan.json"),
            "system_sha256": digest(destination / "system.json"),
            "cases": rows,
        },
    )
    seal(destination / "inference.json")
    (destination / "timings.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    summarize_runtime(destination, plan)
    assert not (destination / "full").exists()
    result = compare(workspace, "runtime", "runtime", "runtime")
    assert result["processing_review"] is (diagnostics is None)
    cases = read(destination / "runtime-report/summary.json")["processing"]["cases"]
    if diagnostics is None:
        assert any(case["status"] == "unknown" for case in cases)
        if dataset == "omnidocbench":
            assert sum(case["status"] == "no_reported_warnings" for case in cases) == 2
        if dataset == "drdocbench-test":
            assert all(case["status"] == "unknown" for case in cases)
    monkeypatch.setattr(cli.Workspace, "discover", lambda: workspace)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "compare",
            "runtime",
            "runtime",
            "--profile",
            "runtime",
            "--fail-on-processing-review",
        ],
    )
    if diagnostics is None:
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 1
    else:
        cli.main()
    before = read(destination / "runtime-report/summary.json")["processing"]
    write(destination / "full/result/unused_display_formula_result.json", [])
    summarize_runtime(destination, plan)
    assert read(destination / "runtime-report/summary.json")["processing"] == before


def test_formula_fallbacks_and_provider_limits_are_review_signals(tmp_path):
    plan = {
        "cases": [{"id": "a", "prediction": "a.md", "images": ["/fixtures/a.jpg"]}],
    }
    write(
        tmp_path / "predictions/a.metadata.json",
        {
            "technical_warnings": [],
            "processing_diagnostics": {
                "pddl_formula_diagnostics": {
                    "attempted": 2,
                    "recognized": 1,
                    "vision_fallbacks": 1,
                    "unrecognized": 1,
                },
                "pddl_external_provider_limits": {"vision": 1},
            },
        },
    )
    result = processing_assessment(tmp_path, plan, "acessilia")
    assert result["status"] == "reported_warnings"
    assert result["cases"][0]["signals"] == [
        "formula_vision_fallback",
        "formulas_unrecognized",
        "external_provider_limits",
    ]


@pytest.mark.parametrize("reported_seconds", [1, 0.01])
def test_quality_report_checks_timings_and_shows_warnings(tmp_path, reported_seconds):
    plan = {
        "fixture": False,
        "cases": [{"id": "a", "prediction": "a.md"}],
        "unique_pages": 1,
        "dataset": "test",
        "dataset_revision": "r",
        "evaluator": {"commit": "c"},
    }
    _write_report_evidence(tmp_path, plan, reported_seconds=reported_seconds)
    if reported_seconds != 1:
        with pytest.raises(ValueError, match="timings.jsonl divergente"):
            summarize(tmp_path, plan, tmp_path, {}, "basic")
        assert not (tmp_path / "summary.json").exists()
        return
    write(tmp_path / "predictions/a.metadata.json", {"technical_warnings": ["falha visual"]})
    summarize(tmp_path, plan, tmp_path, {}, "basic")
    assert read(tmp_path / "summary.json")["processing"]["status"] == "reported_warnings"
    report = (tmp_path / "report.md").read_text()
    assert "falha visual" in report
    assert "não comprova processamento completo" in report


def test_fixture_report_never_claims_system_performance(tmp_path):
    plan = {
        "fixture": True,
        "cases": [{"prediction": "page.md"}],
        "unique_pages": 1,
        "dataset": "test",
        "dataset_revision": "revision",
        "evaluator": {"commit": "commit"},
    }
    summarize(tmp_path, plan, tmp_path, {}, "basic")
    assert "NÃO É SCORE DO ACESSILIA" in (tmp_path / "report.md").read_text()
    assert read(tmp_path / "summary.json")["overall"] is None


def test_document_metrics_require_explicit_stable_document_id(tmp_path):
    destination = tmp_path / "run"
    artifacts = destination / "basic"
    result_dir = artifacts / "result"
    cases = []
    reference_hashes = {}
    for page in (1, 2, 3, 4):
        reference = tmp_path / f"reference-{page}.json"
        if page < 3:
            write(
                reference,
                [{"layout_dets": [{"category_type": "text_block", "order": 0, "text": "ref"}]}],
            )
            reference_hashes[str(reference)] = digest(reference)
        elif page == 3:
            write(
                reference,
                [{"layout_dets": [{"category_type": "table", "order": 0}]}],
            )
            reference_hashes[str(reference)] = digest(reference)
        case_id = f"DOMAIN/document_page_{page}-{page}"
        prediction = f"DOMAIN/document_page_{page}-{page}.md"
        case = {
            "id": case_id,
            "prediction": prediction,
            "images": [f"/fixture/page_{page}.jpg"],
            "references": [str(reference)] if page < 4 else [],
            "document_id": "document",
        }
        cases.append(case)
        prediction_path = destination / "predictions" / prediction
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        prediction_path.write_text("predicted", encoding="utf-8")
    write(
        result_dir / "run_text_block_per_page_edit.json",
        {
            "document_page_1-1.png": 0.2,
            "document_page_2-2.png": 0.4,
            "document_page_3-3.png": 0.8,
            "document_page_4-4.png": 1.0,
        },
    )
    write(
        result_dir / "run_table_result.json",
        [{"img_id": "document_page_3-3.png", "metric": {"TEDS": -0.08766750060649975}}],
    )
    plan = {
        "cases": cases,
        "reference_sha256": reference_hashes,
    }

    coverage, case_metrics, case_coverage, documents = _case_quality_summary(
        destination, plan, artifacts, "basic"
    )

    assert coverage["text_block"]["applicable_cases"] == 2
    assert coverage["text_block"]["metrics"]["Edit_dist"]["unexpected_scored_cases"] == [
        cases[2]["id"]
    ]
    assert coverage["text_block"]["metrics"]["Edit_dist"]["scored_unknown_reference_cases"] == [
        cases[3]["id"]
    ]
    assert case_metrics[cases[0]["id"]]["text_block"]["Edit_dist"] == 0.2
    assert documents["document"]["metrics"]["text_block"]["Edit_dist"] == pytest.approx(0.3)
    assert documents["document"]["case_count"] == 4
    assert documents["document"]["metrics"]["table"]["TEDS"] == pytest.approx(-0.08766750060649975)
    assert documents["document"]["metric_coverage"]["text_block"]["Edit_dist"] == {
        "applicable_cases": 2,
        "scored_applicable_cases": 2,
        "coverage": 1.0,
    }
    assert case_coverage[cases[3]["id"]]["reference"] == "unknown"
    for case in cases:
        case.pop("document_id")
    assert _case_quality_summary(destination, plan, artifacts, "basic")[3] == {}


def test_reference_coverage_follows_each_official_evaluator():
    title = {"category_type": "title", "order": 1}
    ignored = {"category_type": "table", "order": 2, "ignore": True}
    table = {"category_type": "table", "order": 1}
    assert _reference_applicability([{"layout_dets": [title, ignored]}], "omnidocbench") == {
        "text_block": True,
        "table": False,
        "display_formula": False,
        "reading_order": True,
    }
    assert _reference_applicability([{"layout_dets": [table]}], "omnidocbench")["reading_order"]
    assert not _reference_applicability([{"layout_dets": [table]}], "drdocbench-dev")[
        "reading_order"
    ]


@pytest.mark.parametrize(
    "dataset,reference_category,pred_category,accepted",
    [
        ("drdocbench-dev", "equation_isolated", "text_block", True),
        ("drdocbench-dev", "equation_isolated", "equation_inline", False),
        ("drdocbench-dev", "table", "text_block", False),
        ("omnidocbench", "equation_isolated", "text_block", False),
    ],
)
def test_dr_formula_reclassified_as_text_uses_official_result_evidence(
    tmp_path, dataset, reference_category, pred_category, accepted
):
    reference = tmp_path / ("ground-truth.json" if dataset == "omnidocbench" else "reference.json")
    img_id = "formula_page_1-1.jpg"
    write(
        reference,
        [
            {
                "layout_dets": [{"category_type": reference_category, "order": 1}],
                "page_info": {"image_path": img_id},
            }
        ],
    )
    case = {
        "id": "formula_page_1-1",
        "prediction": "formula_page_1-1.md",
        "images": [img_id],
        "references": [str(reference)],
    }
    plan = {
        "dataset": dataset,
        "cases": [case],
        "reference_sha256": {str(reference): digest(reference)},
    }
    result = tmp_path / "basic/result"
    write(result / "benchmark_text_block_per_page_edit.json", {img_id: 0.25})
    write(
        result / "benchmark_text_block_result.json",
        [
            {
                "img_id": img_id,
                "gt_category_type": "equation_isolated",
                "pred_category_type": pred_category,
                "metric": {"Edit_dist": 0.25},
            }
        ],
    )

    coverage, _, cases, _ = _case_quality_summary(tmp_path, plan, tmp_path / "basic", "basic")

    assert cases[case["id"]]["applicable"]["text_block"] is accepted
    assert cases[case["id"]]["applicable"]["reading_order"] is (
        dataset == "omnidocbench" and reference_category == "equation_isolated"
    )
    assert coverage["text_block"]["applicable_cases"] == int(accepted)
    metric = coverage["text_block"]["metrics"]["Edit_dist"]
    assert metric["scored_applicable_cases"] == int(accepted)
    assert metric["unexpected_scored_cases"] == ([] if accepted else [case["id"]])


@pytest.mark.parametrize(
    "profile,timeout", [("unknown", 10), ("basic", 0), ("basic", float("nan"))]
)
def test_invalid_evaluation_parameters_fail_before_creating_artifacts(workspace, profile, timeout):
    with pytest.raises(ValueError):
        evaluate(workspace, "nonexistent", profile, timeout)
    assert not workspace.run_dir("nonexistent").exists()


@pytest.mark.parametrize(
    "error", ["Error: Cannot find module 'match-at'", "CDM sample failed: rendering"]
)
def test_cdm_dependency_failures_cannot_be_reported_as_quality_zero(tmp_path, error):
    (tmp_path / "evaluator.log").write_text(error, encoding="utf-8")
    with pytest.raises(ValueError, match="CDM contém falhas"):
        validate_cdm(tmp_path, {})


def test_cdm_missing_reference_rendering_is_rejected(tmp_path):
    from acessilia_benchmark.io import write

    (tmp_path / "evaluator.log").write_text("CDM: 0", encoding="utf-8")
    write(tmp_path / "result/sample_display_formula_result.json", [{"gt": "x", "pred": "x"}])
    with pytest.raises(ValueError, match="não renderizou"):
        validate_cdm(tmp_path, {"display_formula": {"all": {"CDM": {"all": 0}}}})


def test_overall_score_calculation():
    metrics = {
        "text_block": {"all": {"Edit_dist": {"ALL_page_avg": 0.1}}},
        "table": {"page": {"TEDS": {"ALL": 0.95}}},
        "display_formula": {"page": {"CDM": {"ALL": 0.90}}},
    }
    # ((1 - 0.1)*100 + 95 + 90) / 3 = (90 + 95 + 90) / 3 = 91.666666...
    assert compute_overall(metrics) == pytest.approx(91.66666666666667)


def test_overall_missing_components_returns_none():
    assert compute_overall({}) is None
    assert (
        compute_overall(
            {
                "text_block": {"all": {"Edit_dist": {"ALL_page_avg": 0.1}}},
                "table": {"page": {"TEDS": {"ALL": 0.95}}},
            }
        )
        is None
    )


def test_full_profile_computes_overall_and_renders_report(tmp_path):
    plan = {
        "fixture": True,
        "cases": [{"prediction": "page.md"}],
        "unique_pages": 1,
        "dataset": "omnidocbench",
        "dataset_revision": "revision",
        "evaluator": {"commit": "commit"},
    }
    metrics = {
        "text_block": {"all": {"Edit_dist": {"ALL_page_avg": 0.1}}},
        "table": {"all": {"TEDS": {"all": 1.0}}, "page": {"TEDS": {"ALL": 1.0}}},
        "display_formula": {"all": {"CDM": {"all": 1.0}}, "page": {"CDM": {"ALL": 1.0}}},
    }
    summarize(tmp_path, plan, tmp_path, metrics, "full")
    summary = read(tmp_path / "summary.json")
    expected = ((1 - 0.1) * 100 + 100 + 100) / 3.0
    assert summary["overall"] == pytest.approx(expected)
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Score Overall" in report
    assert f"**Overall: {expected:.4f}**" in report
