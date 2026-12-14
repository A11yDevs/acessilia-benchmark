import hashlib
import sys
from pathlib import Path

import pytest

from acessilia_benchmark import cli
from acessilia_benchmark.core import dr_selection
from acessilia_benchmark.core.runs import load_plan, prepare
from acessilia_benchmark.io import digest, read, seal, write
from acessilia_benchmark.reporting import summarize
from acessilia_benchmark.services import pipeline


def test_packaged_v3_manifest_changes_only_the_three_visual_windows():
    root = Path(__file__).resolve().parents[2]
    manifest = read(root / "selections/drdocbench-48.json")
    replacements = manifest["criteria"]["replaced_windows"]
    originals = {new: old for old, new in replacements.items()}
    ids = manifest["case_ids"]
    assert manifest["selection_policy"] == dr_selection.POLICY
    assert len(ids) == len(set(ids)) == 48
    assert [index for index, case_id in enumerate(ids, 1) if case_id in originals] == [21, 38, 40]
    previous_order = "\n".join(originals.get(case_id, case_id) for case_id in ids)
    assert hashlib.sha256(previous_order.encode()).hexdigest() == (
        "cb8c96fa77a787e643f76492613e1abfa0f400793a450e78c7e72cd4dfa585f2"
    )
    assert all(
        old.split("_page_")[0] == new.split("_page_")[0] for old, new in replacements.items()
    )
    pages = [page for window in manifest["windows"] for page in window["pages"]]
    assert len(pages) == len({page["files"]["image"]["sha256"] for page in pages}) == 96


@pytest.fixture
def dr_selection_file(workspace):
    root = Path(__file__).resolve().parents[2]
    manifest = read(root / "selections/drdocbench-48.json")
    spec = read(root / "datasets/registry.json")["datasets"][dr_selection.DATASET]
    spec["revision"] = manifest["dataset_revision"] = "fixture"
    snapshot = workspace.data / dr_selection.DATASET / spec["revision"]
    files = []
    for row in manifest["windows"]:
        for page in row["pages"]:
            for role, entry in page["files"].items():
                target = snapshot / entry["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                if role == "annotation":
                    blocks = [{"category_type": "text_block", "text": "reference", "order": 1}]
                    if row["selection_phase"] == "reinforcement":
                        blocks = [{"category_type": "figure", "order": 1}]
                    write(
                        target,
                        [
                            {
                                "page_info": {
                                    "page_no": page["page_number"],
                                    "page_attribute": page["attributes"],
                                },
                                "layout_dets": blocks,
                            }
                        ],
                    )
                else:
                    target.write_text(entry["path"], encoding="utf-8")
                entry.update(bytes=target.stat().st_size, sha256=digest(target))
                files.append(entry)
    spec.update(expected_files=len(files), expected_bytes=sum(record["bytes"] for record in files))
    write(
        workspace.root / "datasets/registry.json",
        {"schema_version": 1, "datasets": {dr_selection.DATASET: spec}},
    )
    write(
        snapshot / "download-manifest.json",
        {
            "schema_version": 1,
            "dataset_id": dr_selection.DATASET,
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "split": "dev",
            "files": files,
        },
    )
    manifest["snapshot_inventory_sha256"] = dr_selection.read_inventory(snapshot, spec)[1]
    path = workspace.root / "dr-selection.json"
    write(path, manifest)
    return path, manifest


def test_prepare_binds_drdocbench_files_and_manifest_order(workspace, dr_selection_file):
    path, manifest = dr_selection_file
    destination, plan = prepare(
        workspace,
        dr_selection.DATASET,
        "check",
        workspace.data,
        0,
        42,
        selection_file=path,
    )
    assert [case["id"] for case in plan["cases"]] == manifest["case_ids"]
    assert plan["unique_pages"] == 96
    assert len(plan["reference_sha256"]) == 192
    assert (destination / "selection.json").read_bytes() == path.read_bytes()
    assert load_plan(workspace, "check")[1] == plan

    plan["cases"][:2] = reversed(plan["cases"][:2])
    write(destination / "plan.json", plan)
    seal(destination / "plan.json")
    with pytest.raises(ValueError, match="ordem"):
        load_plan(workspace, "check")


def test_prepare_rejects_wrong_window_size_or_file_hash(workspace, dr_selection_file):
    path, manifest = dr_selection_file
    args = (workspace, dr_selection.DATASET, "check", workspace.data, 0, 42)
    with pytest.raises(ValueError, match="--window-size 2"):
        prepare(*args, window_size=1, selection_file=path)
    manifest["windows"][0]["pages"][0]["files"]["markdown"]["sha256"] = "0" * 64
    write(path, manifest)
    with pytest.raises(ValueError, match="diverge do inventário"):
        prepare(*args, selection_file=path)
    assert not workspace.run_dir("check").exists()


def test_run_cli_preserves_order_and_reports_applicability(
    workspace, dr_selection_file, monkeypatch
):
    path, manifest = dr_selection_file
    monkeypatch.setattr(cli.Workspace, "discover", lambda: workspace)
    monkeypatch.setattr(pipeline, "resolve_python", lambda *_: (Path("/core/python"), {}))
    monkeypatch.setattr(pipeline, "runtime_versions", lambda *_: {})

    def predict(workspace, name, *_args, **_options):
        destination, plan = load_plan(workspace, name)
        assert [case["id"] for case in plan["cases"]] == manifest["case_ids"]
        for case in plan["cases"]:
            prediction = destination / "predictions" / case["prediction"]
            prediction.parent.mkdir(parents=True, exist_ok=True)
            prediction.write_text("reference", encoding="utf-8")

    def evaluate(workspace, name, profile, **_options):
        destination, plan = load_plan(workspace, name)
        artifacts = destination / profile
        first = Path(plan["cases"][0]["prediction"]).with_suffix(".jpg").name
        write(
            artifacts / "result/fixture_text_block_result.json",
            [
                {
                    "img_id": first,
                    "gt": "reference",
                    "pred": "reference",
                    "metric": {"Edit_dist": 0.0},
                },
            ],
        )
        summarize(destination, plan, artifacts, {}, profile)

    monkeypatch.setattr(pipeline, "predict", predict)
    monkeypatch.setattr(pipeline, "evaluate", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "run",
            dr_selection.DATASET,
            "--run",
            "combined",
            "--acessilia-repo",
            "/core",
            "--selection-file",
            str(path),
            "--offline",
            "--skip-setup",
            "--profile",
            "basic",
        ],
    )
    cli.main()
    artifacts = workspace.run_dir("combined") / "basic"
    coverage = read(artifacts / "summary.json")["selection_coverage"]
    assert coverage["planned_cases"] == 48
    assert coverage["scored_cases"] == 1
    assert coverage["not_applicable_cases"] == 10
    assert coverage["applicable_unscored_cases"] == 37
    for filename in ("report.md", "report.html"):
        assert "1/48 janelas pontuadas" in (artifacts / filename).read_text(encoding="utf-8")
