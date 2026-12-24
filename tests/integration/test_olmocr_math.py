"""Exercise the pinned Ai2 renderer with its own Python and Chromium."""

import subprocess
from pathlib import Path

import pytest

from acessilia_benchmark.core.olmocr import DATASET
from acessilia_benchmark.core.workspace import Workspace
from acessilia_benchmark.services.evaluation import olmocr_cache_home
from acessilia_benchmark.services.runtime import (
    evaluator,
    export_olmocr,
    olmocr_environment,
    olmocr_python,
    runtime_versions,
)


@pytest.mark.integration
def test_equivalent_mathml_without_xml_fallback(tmp_path):
    workspace = Workspace(Path(__file__).resolve().parents[2])
    repo, spec = evaluator(workspace, DATASET)
    env = olmocr_environment(workspace)
    versions = runtime_versions(workspace, "full", DATASET, env=env)
    home = olmocr_cache_home(Workspace(tmp_path), spec["commit"], versions)
    env["HOME"] = str(home)
    export_olmocr(repo, spec["commit"], tmp_path / "source")
    env["PYTHONPATH"] = str(tmp_path / "source")
    program = r"""
from olmocr.bench.katex.render import compare_rendered_equations, render_equation

first = render_equation(r"\frac{1}{2}")
second = render_equation(r"\frac12")
different = render_equation(r"\frac{1}{3}")
assert all("semantics" in eq.mathml for eq in (first, second, different))
assert compare_rendered_equations(first, second)
assert not compare_rendered_equations(render_equation("x"), different)
"""
    result = subprocess.run(
        [str(olmocr_python(workspace)), "-c", program],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Error parsing MathML" not in result.stdout
    assert (home / ".cache/olmocr/bench/equations/cache.db").is_file()


@pytest.mark.integration
def test_preflight_rejects_full_chromium_without_headless_shell(tmp_path):
    workspace = Workspace(Path(__file__).resolve().parents[2])
    env = olmocr_environment(workspace)
    full = next(Path(env["PLAYWRIGHT_BROWSERS_PATH"]).glob("chromium-*"))
    (tmp_path / full.name).symlink_to(full, target_is_directory=True)
    env["PLAYWRIGHT_BROWSERS_PATH"] = str(tmp_path)
    with pytest.raises(ValueError, match="headless shell"):
        runtime_versions(workspace, "full", DATASET, env=env)
