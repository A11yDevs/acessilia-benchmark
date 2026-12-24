"""Exercise the pinned Ai2 renderer with its own Python and Chromium."""

import subprocess
from pathlib import Path

import pytest

from acessilia_benchmark.core.olmocr import DATASET
from acessilia_benchmark.core.workspace import Workspace
from acessilia_benchmark.services.runtime import evaluator, olmocr_environment, olmocr_python


@pytest.mark.integration
def test_equivalent_mathml_without_xml_fallback(tmp_path):
    workspace = Workspace(Path(__file__).resolve().parents[2])
    repo, _ = evaluator(workspace, DATASET)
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
        env=olmocr_environment(workspace, repo) | {"HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Error parsing MathML" not in result.stdout
