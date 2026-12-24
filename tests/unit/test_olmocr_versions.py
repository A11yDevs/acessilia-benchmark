import json

import pytest

from acessilia_benchmark.services import runtime


@pytest.mark.parametrize("version", [None, "5.0", "6.0"])
def test_ai2_runtime_requires_all_pins(workspace, monkeypatch, version):
    (workspace.root / runtime.OLMOCR_REQUIREMENTS).write_text(
        "# exact deps\ntyping-extensions==4.0\nlxml==6.0\n"
    )
    packages = {"typing_extensions": "4.0"}
    if version:
        packages["lxml"] = version

    monkeypatch.setattr(runtime, "check_olmocr_installation", lambda *_: "Python 3.11.17")
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *a, **kw: json.dumps(packages))

    def probe():
        return runtime.runtime_versions(workspace, "full", runtime.OLMOCR_DATASET, env={})

    if version == "6.0":
        assert probe()["packages"] == packages
    else:
        with pytest.raises(ValueError, match="lxml==6.0.*setup olmocr-bench"):
            probe()


def test_preflight_reports_headless_launch_failure(workspace, monkeypatch):
    python = runtime.olmocr_python(workspace)
    python.parent.mkdir(parents=True)
    python.touch()

    monkeypatch.setattr(runtime, "check_olmocr_python", lambda *_: "Python 3.11.17")

    def fail(command, **kwargs):
        assert "chromium.launch(headless=True" in command[2]
        assert kwargs["timeout"] and kwargs["check"]
        raise runtime.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(runtime.subprocess, "run", fail)
    with pytest.raises(ValueError, match="Chromium headless.*setup olmocr-bench"):
        runtime.check_olmocr_installation(workspace, {})


def test_wrong_python_blocks_setup_and_preflight_before_install_or_launch(workspace, monkeypatch):
    python = runtime.olmocr_python(workspace)
    python.parent.mkdir(parents=True)
    python.touch()
    spec = {"directory": "ai2", "commit": "fixed"}
    repo = workspace.root / "vendor/ai2"
    (repo / ".git").mkdir(parents=True)
    dataset = runtime.OLMOCR_DATASET
    monkeypatch.setattr(runtime, "load_registry", lambda _: {dataset: {"evaluator": spec}})
    monkeypatch.setattr(runtime, "git", lambda _, *args: "fixed" if "rev-parse" in args else "")
    monkeypatch.setattr(runtime.shutil, "which", lambda _: "/bin/uv")
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *a, **kw: "Python 3.11.16")
    monkeypatch.setattr(
        runtime.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected install or launch")
    )
    with pytest.raises(ValueError, match="3.11.16.*3.11.17.*setup olmocr-bench"):
        runtime.setup(workspace, dataset)
    with pytest.raises(ValueError, match="3.11.16.*3.11.17"):
        runtime.runtime_versions(workspace, "full", dataset, env={})
