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
    runtime_versions(workspace, "full", DATASET, env=env)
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
    import sqlite3

    def render(home):
        result = subprocess.run(
            [str(olmocr_python(workspace)), "-c", program],
            env=env | {"HOME": home},
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "Error parsing MathML" not in result.stdout
        db = Path(home) / ".cache/olmocr/bench/equations/cache.db"
        assert db.is_file()
        return db

    with olmocr_cache_home(tmp_path) as first:
        db = render(first)
        with sqlite3.connect(db) as connection:
            assert (
                connection.execute("UPDATE equations SET error='modified', mathml=''").rowcount > 0
            )
        connection.close()
        with olmocr_cache_home(tmp_path) as second:
            assert render(second) != db


@pytest.mark.integration
def test_preflight_rejects_full_chromium_without_headless_shell(tmp_path):
    workspace = Workspace(Path(__file__).resolve().parents[2])
    env = olmocr_environment(workspace)
    full = next(Path(env["PLAYWRIGHT_BROWSERS_PATH"]).glob("chromium-*"))
    (tmp_path / full.name).symlink_to(full, target_is_directory=True)
    env["PLAYWRIGHT_BROWSERS_PATH"] = str(tmp_path)
    with pytest.raises(ValueError, match="headless shell"):
        runtime_versions(workspace, "full", DATASET, env=env)
