"""Setup seletivo só prepara recursos quando o dataset tem avaliador."""

import pytest

from acessilia_benchmark.io import write
from acessilia_benchmark.services import runtime


@pytest.fixture
def setup_registry(workspace):
    evaluators = {
        name: {"url": f"https://example.invalid/{name}", "directory": name, "commit": "fixed"}
        for name in ("drdocbench-dev", "omnidocbench")
    }
    write(
        workspace.root / "datasets/registry.json",
        {
            "schema_version": 1,
            "datasets": {
                **{name: {"evaluator": spec} for name, spec in evaluators.items()},
                "drdocbench-test": {"evaluator": None},
            },
        },
    )
    return evaluators


@pytest.mark.parametrize("uv_installed", [False, True])
def test_unlabelled_setup_needs_no_uv_or_shared_environment(
    workspace, setup_registry, monkeypatch, capsys, uv_installed
):
    calls = []

    def which(name):
        calls.append(name)
        return "/bin/uv" if uv_installed else None

    def unexpected(*args, **kwargs):
        pytest.fail("Setup sem avaliador não deve executar processos.")

    monkeypatch.setattr(runtime.shutil, "which", which)
    monkeypatch.setattr(runtime.subprocess, "run", unexpected)
    monkeypatch.setattr(runtime, "git", unexpected)
    runtime.setup(workspace, "drdocbench-test")

    assert calls == []
    assert not (workspace.root / "vendor").exists()
    assert not (workspace.root / "evaluation/.venv").exists()
    assert (workspace.root / "evaluation/uv.lock").read_text() == "frozen environment"
    assert "drdocbench-test não possui avaliador" in capsys.readouterr().out


@pytest.mark.parametrize("dataset", [None, "drdocbench-dev", "omnidocbench"])
def test_setup_with_evaluator_preserves_sync_and_selected_repositories(
    workspace, setup_registry, monkeypatch, dataset
):
    for spec in setup_registry.values():
        (workspace.root / "vendor" / spec["directory"] / ".git").mkdir(parents=True)
    checked_repos = set()

    def git(repo, *args):
        checked_repos.add(repo.name)
        return "fixed" if "rev-parse" in args else ""

    commands = []
    monkeypatch.setattr(runtime, "git", git)
    monkeypatch.setattr(runtime.shutil, "which", lambda name: "/bin/uv")
    monkeypatch.setattr(
        runtime.subprocess, "run", lambda command, **kwargs: commands.append(command)
    )
    runtime.setup(workspace, dataset)

    assert checked_repos == (set(setup_registry) if dataset is None else {dataset})
    assert commands == [
        [
            "uv",
            "sync",
            "--project",
            str(workspace.root / "evaluation"),
            "--python",
            runtime.EVALUATION_PYTHON_VERSION,
            "--frozen",
        ]
    ]


def test_setup_with_evaluator_still_requires_uv(workspace, setup_registry, monkeypatch):
    monkeypatch.setattr(runtime.shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="Instale uv"):
        runtime.setup(workspace, "drdocbench-dev")
    assert not (workspace.root / "vendor").exists()
