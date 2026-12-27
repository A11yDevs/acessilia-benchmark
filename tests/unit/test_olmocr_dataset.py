import json
import shutil
from pathlib import Path

import pytest

from acessilia_benchmark.core.olmocr import pdf_cases, read_tests
from acessilia_benchmark.io import digest, read, seal, write
from acessilia_benchmark.services.olmocr import group_counts, parse_official_summary, stage_inputs


def test_stage_keeps_matching_assertions_and_counts_only_generated_baselines(
    tmp_path, pin_olmocr_inventory
):
    snapshot = tmp_path / "snapshot"
    bench = snapshot / "bench_data"
    rows = [
        {"pdf": "math/shared.pdf", "page": 1, "id": "math", "type": "math"},
        {"pdf": "tables/shared.pdf", "page": 1, "id": "table", "type": "table"},
        {"pdf": "math/shared.pdf", "page": 1, "id": "native", "type": "baseline"},
        {"pdf": "tables/other.pdf", "page": 1, "id": "other", "type": "table"},
    ]
    for row in rows:
        pdf = bench / "pdfs" / row["pdf"]
        pdf.parent.mkdir(parents=True, exist_ok=True)
        pdf.write_bytes(b"PDF used as an opaque input in the unit test")
    references = {}
    for name, group in (("first.jsonl", rows[:2]), ("second.jsonl", rows[2:])):
        reference = bench / name
        reference.write_text("\n".join(map(json.dumps, group)), encoding="utf-8")
        references[str(reference)] = digest(reference)
    spec = pin_olmocr_inventory(snapshot)
    (bench / "extra.jsonl").write_text("Invalid but outside the pinned inventory", encoding="utf-8")

    destination = tmp_path / "run"
    stage = tmp_path / "stage"
    cases = [case for _, case in pdf_cases(snapshot, spec) if case["id"].endswith("/shared")]
    assert {case["prediction"] for case in cases} == {
        "math/shared_pg1_repeat1.md",
        "tables/shared_pg1_repeat1.md",
    }
    for case in cases:
        target = destination / "predictions" / case["prediction"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("Markdown from candidate", encoding="utf-8")
    plan = {"cases": cases, "snapshot": str(snapshot), "reference_sha256": references}
    plan["input_sha256"] = {path: digest(Path(path)) for c in cases for path in c["images"]}
    hashes = {c["prediction"]: digest(destination / "predictions" / c["prediction"]) for c in cases}
    tests = stage_inputs(destination, plan, stage, hashes)
    original = bench / "pdfs/math/shared.pdf"
    staged = stage / "pdfs/math/shared.pdf"
    saved = original.read_bytes()
    original.write_bytes(b"transient change")
    assert not staged.is_symlink()
    assert staged.read_bytes() == saved
    original.write_bytes(saved)
    assert tests["tables/shared.pdf_baseline"] == ("tables/shared.pdf", "baseline")
    assert tests["native"] == ("math/shared.pdf", "second.jsonl")
    assert group_counts(tests) == {
        "first.jsonl": 2,
        "second.jsonl": 1,
        "baseline": 1,
    }
    assert list(read_tests(stage / "second.jsonl")) == [rows[2]]
    assert sorted(
        path.relative_to(stage / "pdfs").as_posix() for path in (stage / "pdfs").rglob("*.pdf")
    ) == [
        "math/shared.pdf",
        "tables/shared.pdf",
    ]


def test_rejects_failed_candidate_and_report_with_wrong_macro_average():
    counts = "        table_tests.jsonl : 50.0% (1/2 tests)\n"
    for score in ("FAILED (errors)", "100.0%"):
        with pytest.raises(ValueError, match="oficial"):
            parse_official_summary(f"acessilia : Average Score: {score}\n{counts}")


@pytest.mark.parametrize(
    "statuses",
    [
        (),
        ("FAILED (errors)", "100.0%"),
        ("100.0%", "FAILED (errors)"),
        ("100.0%", "100.0%"),
        ("100.0%", "0.0%"),
        ("100.0% FAILED (errors)",),
        ("100.04%",),
        ("100.1%",),
    ],
)
def test_rejects_invalid_candidate_summary_before_reporting(tmp_path, statuses):
    from acessilia_benchmark.services.olmocr import summarize

    headers = "".join(f"acessilia : Average Score: {status}\n" for status in statuses)
    (tmp_path / "evaluator.log").write_text(
        headers + "  baseline : 100.0% (1/1 tests)\n", encoding="utf-8"
    )
    plan = {
        "fixture": False,
        "dataset": "olmocr-bench",
        "dataset_revision": "r",
        "unique_pages": 1,
        "cases": [{"id": "a", "references": []}],
    }
    binding = {"prediction_origin": {"kind": "imported"}}
    with pytest.raises(ValueError, match="oficial"):
        summarize(tmp_path, plan, tmp_path, {"a": ("a.pdf", "baseline")}, "basic", binding)
    assert not (tmp_path / "summary.json").exists()
    assert not (tmp_path / "report.html").exists()


def test_candidate_summary_ignores_other_scores_and_accepts_zero():
    log = (
        "  Average Score: 50.0% (95% CI: [0.0%, 100.0%]) over 1 tests.\n"
        "other : Average Score: FAILED (errors)\n"
        "acessilia            : Average Score: 0.0% ± 0.0% (average of per-JSONL scores)\r\n"
        "  baseline : 0.0% (0/1 tests)\r\n"
    )
    assert parse_official_summary(log)[0] == 0.0


@pytest.mark.parametrize("percentage", ["0.0%", "999.0%", "...%", "NaN%", "100.0"])
def test_rejects_invalid_group_percentage_even_with_correct_average(percentage):
    log = (
        "acessilia : Average Score: 100.0%\n"
        "    baseline : 100.0% (1/1 tests)\n"
        f"    math.jsonl : {percentage} (1/1 tests)\n"
    )
    with pytest.raises(ValueError, match=r"Percentual.*math\.jsonl"):
        parse_official_summary(log)


def test_group_percentage_uses_ai2_rounding_without_rounding_the_score():
    log = "acessilia : Average Score: 6.2%\n    math.jsonl : 6.2% (1/16 tests)\n"
    assert parse_official_summary(log)[0] == 6.25
    with pytest.raises(ValueError, match="Percentual"):
        parse_official_summary(log.replace("6.2% (", "6.3% ("))


def test_reads_padded_group_names_in_official_summary():
    log = (
        "acessilia            : Average Score: 75.0% ± 0.0% (average of per-JSONL scores)\n"
        "    Results by JSONL file:\n"
        "        arxiv_math.jsonl              : 50.0% (1/2 tests)\n"
        "        baseline                      : 100.0% (1/1 tests)\n"
    )
    assert parse_official_summary(log) == (
        75.0,
        {"arxiv_math.jsonl": {"passed": 1, "tests": 2}, "baseline": {"passed": 1, "tests": 1}},
    )


@pytest.mark.parametrize("fixture", [True, False])
def test_olmocr_report_titles_identify_selfchecks(tmp_path, fixture):
    from acessilia_benchmark.services.olmocr import summarize

    plan = {
        "fixture": fixture,
        "dataset": "olmocr-bench",
        "dataset_revision": "r",
        "unique_pages": 1,
        "cases": [{"id": "a", "references": []}],
    }
    binding = {"prediction_origin": {"kind": "selfcheck" if fixture else "imported"}}
    (tmp_path / "evaluator.log").write_text(
        "acessilia : Average Score: 100.0%\n  baseline : 100.0% (1/1 tests)\n",
        encoding="utf-8",
    )
    summarize(tmp_path, plan, tmp_path, {"a": ("a.pdf", "baseline")}, "basic", binding)
    for suffix in ("md", "html"):
        report = (tmp_path / f"report.{suffix}").read_text(encoding="utf-8")
        assert ("AUTOVERIFICAÇÃO" in report) == fixture
        assert ("NÃO É SCORE DO ACESSILIA" in report) == fixture
        assert ("Avaliação oficial do olmOCR-Bench" in report) != fixture
        assert "not_available" in report
        if fixture:
            assert report.index("NÃO É SCORE DO ACESSILIA") < report.index("Score oficial da Ai2")


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Modelo A", "`Modelo A`"),
        (
            "Modelo `A`\n\n## Rodada de controle\n\nVersão 2",
            "`` Modelo `A` ## Rodada de controle Versão 2 ``",
        ),
        ("``A``", "``` ``A`` ```"),
        ("A\r\n# B\r[link](url)\u2028<em>C</em>", "`A # B [link](url) <em>C</em>`"),
        ("  \n ", "`imported`"),
    ],
)
def test_imported_label_is_one_markdown_code_span(tmp_path, label, expected):
    from acessilia_benchmark.services.olmocr import summarize

    plan = {
        "fixture": False,
        "dataset": "olmocr-bench",
        "dataset_revision": "r",
        "unique_pages": 1,
        "cases": [{"id": "a", "references": []}],
    }
    binding = {"prediction_origin": {"kind": "imported", "label": label}}
    (tmp_path / "evaluator.log").write_text(
        "acessilia : Average Score: 100.0%\n  baseline : 100.0% (1/1 tests)\n",
        encoding="utf-8",
    )
    summarize(tmp_path, plan, tmp_path, {"a": ("a.pdf", "baseline")}, "basic", binding)
    lines = (tmp_path / "report.md").read_text(encoding="utf-8").splitlines()
    assert lines[2].endswith(f"previsões {expected}")
    assert lines[3].startswith("Revisão do dataset")
    summary = read(tmp_path / "summary.json")
    assert summary["prediction_origin"]["label"] == label
    assert summary["overall"] == 100.0


def test_pinned_inventory_rejects_rehashed_annotations(workspace):
    import hashlib

    from acessilia_benchmark.core.catalog import MANIFEST, verify
    from acessilia_benchmark.core.olmocr import DATASET, verify_plan_inventory

    root = workspace.data / DATASET / "fixture"
    path = root / "bench_data/example.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text('{"max_diffs":5}\n')
    row = {"path": "bench_data/example.jsonl", "bytes": path.stat().st_size, "sha256": digest(path)}
    identity = {"repo_id": "example", "revision": "fixture", "split": "benchmark"}
    manifest = dict(identity, schema_version=1, dataset_id=DATASET, files=[row])
    write(root / MANIFEST, manifest)
    canonical = json.dumps(
        [[row["path"], row["bytes"], row["sha256"]]], separators=(",", ":")
    ).encode()
    spec = dict(
        identity,
        expected_files=1,
        expected_bytes=row["bytes"],
        inventory_sha256=hashlib.sha256(canonical).hexdigest(),
    )
    verify(DATASET, spec, workspace.data)
    path.write_text('{"max_diffs":0}\n')
    plan = {
        "snapshot": str(root),
        "input_sha256": {},
        "reference_sha256": {str(path): digest(path)},
    }
    with pytest.raises(ValueError, match="inventário canônico"):
        verify_plan_inventory(plan, spec)
    row["sha256"] = digest(path)
    write(root / MANIFEST, manifest)
    with pytest.raises(ValueError, match="Inventário olmOCR"):
        verify(DATASET, spec, workspace.data)
    with pytest.raises(ValueError, match="Inventário olmOCR"):
        verify_plan_inventory(plan, spec)


@pytest.mark.parametrize("edited", ["prediction", "annotation", "pdf"])
def test_stage_rejects_transient_source_edits(tmp_path, monkeypatch, edited):
    bench = tmp_path / "bench_data"
    pdf = bench / "pdfs/a.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"PDF")
    ref = bench / "tests.jsonl"
    ref.write_text('{"id":"a","pdf":"a.pdf","type":"baseline"}')
    prediction = tmp_path / "predictions/a.md"
    prediction.parent.mkdir()
    prediction.write_text("original")
    plan = {
        "snapshot": str(tmp_path),
        "input_sha256": {str(pdf): digest(pdf)},
        "reference_sha256": {str(ref): digest(ref)},
        "cases": [{"images": [str(pdf)], "prediction": "a.md"}],
    }
    hashes = {"a.md": digest(prediction)}
    copy = shutil.copyfile
    read_bytes = Path.read_bytes

    def transient_copy(src, dst):
        if src != (pdf if edited == "pdf" else prediction):
            return copy(src, dst)
        saved = src.read_bytes()
        try:
            src.write_bytes(b"")
            return copy(src, dst)
        finally:
            src.write_bytes(saved)

    def transient_read(path):
        saved = read_bytes(path)
        if path != ref:
            return saved
        try:
            path.write_bytes(saved + b" ")
            return read_bytes(path)
        finally:
            path.write_bytes(saved)

    if edited in ("prediction", "pdf"):
        monkeypatch.setattr(shutil, "copyfile", transient_copy)
        message = "diverge do plano: a.pdf" if edited == "pdf" else "diverge do manifesto: a.md"
    else:
        monkeypatch.setattr(Path, "read_bytes", transient_read)
        message = "divergentes do plano: tests.jsonl"
    with pytest.raises(ValueError, match=message):
        stage_inputs(tmp_path, plan, tmp_path / "stage", hashes)
    assert digest(pdf) == plan["input_sha256"][str(pdf)]
    assert digest(prediction) == hashes["a.md"]
    assert digest(ref) == plan["reference_sha256"][str(ref)]


def _bind_inference(dst):
    evidence = dst / "inference.json"
    system = dst / "system.json"
    if not system.exists():
        write(system, {"engine": "structure"})
    write(evidence, {**read(evidence), "system_sha256": digest(system)})
    seal(evidence)
    timings = dst / "timings.jsonl"
    timings.write_text("".join(json.dumps(row) + "\n" for row in read(evidence)["cases"]))
    manifest = dst / "prediction-manifest.json"
    origin = {"kind": "acessilia"}
    write(
        manifest,
        {"origin": origin, "evidence": {p.name: digest(p) for p in (evidence, timings, system)}},
    )
    seal(manifest)
    return {"prediction_origin": origin, "prediction_manifest_sha256": digest(manifest)}


@pytest.mark.parametrize("profile", ["basic", "full"])
@pytest.mark.parametrize("change", ["inference", "resealed", "manifest", "system"])
def test_ai2_summary_rejects_evidence_changes_after_validation(tmp_path, profile, change):
    from acessilia_benchmark.services import olmocr

    path = tmp_path / "inference.json"
    write(path, {"cases": [{"id": "a", "seconds": 10}]})
    binding = _bind_inference(tmp_path)
    artifacts = tmp_path / profile
    artifacts.mkdir()
    (artifacts / "evaluator.log").write_text(
        "acessilia : Average Score: 100.0%\n  baseline : 100.0% (1/1 tests)\n"
    )
    if change == "system":
        write(tmp_path / "system.json", {"engine": "pipeline"})
    else:
        write(path, {"cases": [{"id": "a", "seconds": 0.01}]})
    if change == "resealed":
        seal(path)
    elif change == "manifest":
        _bind_inference(tmp_path)
    with pytest.raises(
        ValueError,
        match="Sistema alterado|integridade|divergente do manifesto|Manifesto de previsões",
    ):
        olmocr.summarize(tmp_path, {}, artifacts, {"a": ("a.pdf", "baseline")}, profile, binding)
    assert not (artifacts / "summary.json").exists()


@pytest.mark.parametrize("profile", ["basic", "full"])
@pytest.mark.parametrize(
    "policy,hit,affected",
    [
        (True, False, set()),
        (False, False, {"base", "candidate"}),
        (True, True, {"candidate"}),
        (True, None, {"candidate"}),
    ],
)
def test_quality_comparison_reports_structure_cache(
    workspace, monkeypatch, profile, policy, hit, affected
):
    from acessilia_benchmark.services import comparison, olmocr

    plan = {
        "fixture": False,
        "dataset": "olmocr-bench",
        "dataset_revision": "r",
        "unique_pages": 1,
        "window_size": 1,
        "evaluator": {},
        "environment_lock_sha256": "lock",
        "reference_sha256": {},
        "input_sha256": {"a.pdf": "hash"},
        "cases": [{"id": "a", "images": ["a.pdf"], "prediction": "a.md", "references": []}],
    }
    for name, requested, cached, seconds in (
        ("base", True, False, 10),
        ("candidate", policy, hit, 1),
    ):
        dst = workspace.run_dir(name)
        metadata = dst / "predictions/a.metadata.json"
        write(
            metadata,
            {
                "technical_warnings": ["provider <indisponível>"] if cached else [],
                "processing_diagnostics": {"pddl_formula_diagnostics": {}},
                "structure_execution": {
                    "requested_use_remote_cache": requested,
                    "provenance": {"cache_hit": cached},
                },
            },
        )
        write(dst / "system.json", {"engine": "structure"})
        write(
            dst / "inference.json",
            {
                "cases": [
                    {
                        "id": "a",
                        "pages": 1,
                        "status": "ok",
                        "metadata_sha256": digest(metadata),
                        "seconds": seconds,
                    }
                ]
            },
        )
        artifacts = dst / profile
        artifacts.mkdir()
        (artifacts / "evaluator.log").write_text(
            "acessilia : Average Score: 100.0%\n  baseline : 100.0% (1/1 tests)\n"
        )
        olmocr.summarize(
            dst,
            plan,
            artifacts,
            {"a": ("a.pdf", "baseline")},
            profile,
            _bind_inference(dst),
        )

        for suffix in ("md", "html"):
            report = (artifacts / f"report.{suffix}").read_text()
            assert "100.0%" in report
            assert f"hits={int(cached is True)}" in report
            assert f"desconhecidas={int(cached is None)}" in report
            if cached:
                assert "reported_warnings" in report
                assert "provider &lt;indisponível&gt;" in report
                assert "a: " in report
            else:
                assert "no_reported_warnings" in report

    def load(workspace, name, profile):
        return plan, read(workspace.run_dir(name) / profile / "summary.json")

    monkeypatch.setattr(comparison, "_load", load)
    html = workspace.root / "compare.html"
    result = comparison.compare(workspace, "base", "candidate", profile, html_output=html)
    assert result["verdict"] == "no_regression"
    assert result["runtime_deltas"]["total_seconds"] == -9
    assert result["runtime"]["candidate"]["remote_cache"]["hits"] == int(hit is True)
    assert set(result["cache_warnings"]) == affected
    assert result["processing_review"] is bool(affected)
    assert ("Cache remoto de structure" in html.read_text()) is bool(affected)


@pytest.mark.parametrize("edited", ["manifest", "annotations"])
def test_prepare_rejects_transient_inventory_edits(
    workspace, monkeypatch, edited, pin_olmocr_inventory
):

    from acessilia_benchmark.core import runs, sampling
    from acessilia_benchmark.core.catalog import MANIFEST
    from acessilia_benchmark.core.olmocr import DATASET

    root = workspace.data / DATASET / "fixture"
    pdf = root / "bench_data/pdfs/math/a.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"pdf")
    annotations = root / "bench_data/math.jsonl"
    annotations.write_text(json.dumps({"id": "one", "pdf": "math/a.pdf", "page": 1}))
    second = root / "bench_data/second.jsonl"
    second.write_text(json.dumps({"id": "two", "pdf": "math/a.pdf", "page": 1}))
    spec = pin_olmocr_inventory(root, repo_id="example", revision="fixture", split="benchmark")
    files = read(root / MANIFEST)["files"]
    for module in (runs, sampling):
        monkeypatch.setattr(module, "load_registry", lambda workspace: {DATASET: spec})
    original = runs.ordered_cases
    target = root / MANIFEST if edited == "manifest" else annotations

    def transient(*args):
        saved = target.read_bytes()
        try:
            if edited == "manifest":
                write(target, {"files": files[1:]})
            else:
                target.write_bytes(b"")
            yield from original(*args)
        finally:
            target.write_bytes(saved)

    monkeypatch.setattr(runs, "ordered_cases", transient)
    with pytest.raises(ValueError, match="Inventário olmOCR|Anotações Ai2"):
        runs.prepare(workspace, DATASET, "edited", workspace.data, None, 42)
    assert not workspace.run_dir("edited").exists()


@pytest.fixture
def olmocr_workspace(workspace, pin_olmocr_inventory):
    from acessilia_benchmark.core.olmocr import DATASET

    root = workspace.data / DATASET / "fixture"
    bench = root / "bench_data"
    (bench / "pdfs").mkdir(parents=True)
    for stem in ("a", "b", "c"):
        (bench / "pdfs" / stem).mkdir()
        (bench / f"pdfs/{stem}/page.pdf").write_bytes(stem.encode())
        for group in ("math", "tables"):
            row = {"id": f"{stem}-{group}", "pdf": f"{stem}/page.pdf", "page": 1}
            (bench / f"{stem}-{group}.jsonl").write_text(json.dumps(row))
    spec = pin_olmocr_inventory(
        root,
        repo_id="example",
        revision="fixture",
        split="benchmark",
        evaluator={"commit": "fixture"},
    )
    write(
        workspace.root / "datasets/registry.json",
        {"schema_version": 1, "datasets": {DATASET: spec}},
    )
    (workspace.root / "evaluation/olmocr-requirements.txt").write_text("fixture")
    return workspace


@pytest.mark.parametrize("change", ["missing", "hash_only", "swapped", "extra", "valid_subset"])
def test_load_plan_checks_exact_olmocr_coverage(olmocr_workspace, change):
    from acessilia_benchmark.core.olmocr import DATASET
    from acessilia_benchmark.core.runs import load_plan, prepare

    workspace = olmocr_workspace
    bench = workspace.data / DATASET / "fixture/bench_data"
    dst, plan = prepare(workspace, DATASET, "legacy", workspace.data, 2, 42)
    first, second = [case["references"] for case in plan["cases"]]
    hashes = plan["reference_sha256"]
    if change == "valid_subset":
        assert len(hashes) == 4
        assert load_plan(workspace, "legacy")[1] == plan
        return
    if change in ("missing", "hash_only"):
        del hashes[first[-1]]
        if change == "missing":
            first.pop()
    elif change == "swapped":
        first[0], second[0] = second[0], first[0]
    else:
        extra = next(p for p in bench.glob("*.jsonl") if str(p) not in hashes)
        hashes[str(extra)] = digest(extra)
    # Model a legacy prepare that sealed an incomplete mapping with valid file hashes.
    write(dst / "plan.json", plan)
    seal(dst / "plan.json")
    with pytest.raises(ValueError, match="Cobertura.*olmOCR"):
        load_plan(workspace, "legacy")


@pytest.mark.parametrize(
    "change",
    ["missing_group", "replacement", "reordered", "wrong_seed", "negative_limit", "missing_limit"],
)
def test_load_plan_rejects_noncanonical_pdf_selection(olmocr_workspace, change):
    from acessilia_benchmark.core.olmocr import DATASET
    from acessilia_benchmark.core.runs import load_plan, prepare

    workspace = olmocr_workspace
    dst, plan = prepare(workspace, DATASET, "legacy", workspace.data, 0, 42)
    if change in ("missing_group", "replacement"):
        # Drop a category together with its evidence, as an incomplete inventory would.
        removed = plan["cases"].pop(-1 if change == "missing_group" else 0)
        for path in removed["references"]:
            del plan["reference_sha256"][path]
        del plan["input_sha256"][removed["images"][0]]
        plan["windows"] = plan["unique_pages"] = 2
        if change == "replacement":
            plan["limit"] = 2
    elif change == "reordered":
        plan["cases"].reverse()
    elif change == "missing_limit":
        del plan["limit"]
    elif change == "wrong_seed":
        plan["seed"] = 17
    else:
        plan["limit"] = -1
    write(dst / "plan.json", plan)
    seal(dst / "plan.json")
    with pytest.raises(ValueError, match="Seleção.*olmOCR"):
        load_plan(workspace, "legacy")


@pytest.mark.parametrize("limit", [0, 1, 5])
def test_load_plan_accepts_seeded_pdf_selection(olmocr_workspace, limit):
    from acessilia_benchmark.core.olmocr import DATASET
    from acessilia_benchmark.core.runs import load_plan, prepare

    workspace = olmocr_workspace
    _, plan = prepare(workspace, DATASET, "valid", workspace.data, limit, 17)
    assert load_plan(workspace, "valid")[1] == plan


def test_prepare_none_matches_unlimited_selection(olmocr_workspace):
    from acessilia_benchmark.core.olmocr import DATASET
    from acessilia_benchmark.core.runs import load_plan, prepare

    w = olmocr_workspace
    dst, plan = prepare(w, DATASET, "none", w.data, None, 42)
    _, unlimited = prepare(w, DATASET, "zero", w.data, 0, 42)
    assert read(dst / "plan.json")["limit"] == 0
    assert load_plan(w, "none")[1] == plan
    assert plan["cases"] == unlimited["cases"]
    assert len(plan["cases"]) == 3


@pytest.mark.parametrize("original_limit", [0, 1])
def test_legacy_null_limit_requires_full_selection(olmocr_workspace, original_limit):
    from acessilia_benchmark.core.olmocr import DATASET
    from acessilia_benchmark.core.runs import load_plan, prepare

    w = olmocr_workspace
    dst, plan = prepare(w, DATASET, "legacy", w.data, original_limit, 42)
    path = dst / "plan.json"
    plan["limit"] = None
    write(path, plan)
    seal(path)
    before = digest(path)
    if original_limit:
        with pytest.raises(ValueError, match="Seleção de PDFs"):
            load_plan(w, "legacy")
    else:
        assert load_plan(w, "legacy")[1] == {**plan, "limit": 0}
    assert digest(path) == before


@pytest.mark.parametrize("limit", [False, "0", 0.0, -1])
def test_invalid_limits_are_not_unlimited(olmocr_workspace, limit):
    from acessilia_benchmark.core.olmocr import DATASET
    from acessilia_benchmark.core.runs import load_plan, prepare

    w = olmocr_workspace
    with pytest.raises(ValueError, match="limite"):
        prepare(w, DATASET, "invalid", w.data, limit, 42)
    assert not w.run_dir("invalid").exists()
    dst, plan = prepare(w, DATASET, "legacy", w.data, 0, 42)
    plan["limit"] = limit
    write(dst / "plan.json", plan)
    seal(dst / "plan.json")
    with pytest.raises(ValueError, match="limite"):
        load_plan(w, "legacy")


@pytest.mark.parametrize("seed", [None, "42", False, True, 42.0])
def test_olmocr_rejects_non_integer_seed_on_prepare_and_load(olmocr_workspace, seed):
    from acessilia_benchmark.core.olmocr import DATASET
    from acessilia_benchmark.core.runs import load_plan, prepare

    w = olmocr_workspace
    with pytest.raises(ValueError, match="semente inválida"):
        prepare(w, DATASET, "invalid", w.data, 2, seed)
    assert not w.run_dir("invalid").exists()

    dst, plan = prepare(w, DATASET, "legacy", w.data, 2, 42)
    plan["seed"] = seed
    write(dst / "plan.json", plan)
    seal(dst / "plan.json")
    with pytest.raises(ValueError, match="semente inválida"):
        load_plan(w, "legacy")


@pytest.mark.parametrize("seed", [0, -1])
def test_olmocr_preserves_integer_seed(olmocr_workspace, seed):
    from acessilia_benchmark.core.olmocr import DATASET
    from acessilia_benchmark.core.runs import load_plan, prepare

    w = olmocr_workspace
    _, plan = prepare(w, DATASET, "valid", w.data, 2, seed)
    assert plan["seed"] == seed
    assert load_plan(w, "valid")[1] == plan


def test_formula_diagnostics_verify_the_bytes_parsed(tmp_path, monkeypatch):
    from acessilia_benchmark import reporting

    path = tmp_path / "math.jsonl"
    original = json.dumps({"pdf": "math/a.pdf", "type": "math"}).encode()
    path.write_bytes(original)
    plan = {
        "dataset": "olmocr-bench",
        "reference_sha256": {str(path): digest(path)},
        "cases": [{"id": "math/a", "references": [str(path)]}],
    }
    assert reporting.runtime_formula_cases(tmp_path, plan) == {"math/a"}
    read_rows = reporting.olmocr.read_tests

    def transient_edit(filename, **kwargs):
        path.write_bytes(original.replace(b'"math"', b'"table"'))
        try:
            yield from read_rows(filename, **kwargs)
        finally:
            path.write_bytes(original)

    monkeypatch.setattr(reporting.olmocr, "read_tests", transient_edit)
    with pytest.raises(ValueError, match="Anotações Ai2 divergentes"):
        reporting.runtime_formula_cases(tmp_path, plan)
    assert path.read_bytes() == original
