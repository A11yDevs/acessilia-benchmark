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

    answers = iter(["Python 3.11", json.dumps(packages)])
    monkeypatch.setattr(runtime, "check_olmocr_installation", lambda *_: None)
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *a, **kw: next(answers))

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

    def fail(command, **kwargs):
        assert "chromium.launch(headless=True" in command[2]
        assert kwargs["timeout"] and kwargs["check"]
        raise runtime.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(runtime.subprocess, "run", fail)
    with pytest.raises(ValueError, match="Chromium headless.*setup olmocr-bench"):
        runtime.check_olmocr_installation(workspace, {})
