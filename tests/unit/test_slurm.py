"""Run the Slurm entrypoint locally without scheduling jobs or contacting providers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def run_job(tmp_path):
    # Execute the script's Python checks, but only record benchmark commands.
    uv = tmp_path / "uv"
    uv.write_text(
        """#!/bin/bash
set -eu
[[ "$1" == run && "$2" == --no-sync ]]
shift 2
if [[ "$1" == python ]]; then
    shift
    exec "$TEST_PYTHON" "$@"
fi
[[ "$1" == acessilia-benchmark ]]
echo "$2" >> calls
"""
    )
    uv.chmod(0o755)

    def run(**options):
        env = {
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "TEST_PYTHON": sys.executable,
            "PYTHONPATH": str(ROOT / "src"),
            "ACESSILIA_BENCHMARK_WORKSPACE": str(tmp_path),
            "ACESSILIA_REPO": str(tmp_path / "core"),
            "RUN": "probe",
            "DATASET": "olmocr-bench",
            **options,
        }
        return subprocess.run(
            ["bash", ROOT / "scripts/slurm/benchmark.sbatch"],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )

    return run


@pytest.mark.parametrize("option", ["TIMEOUT", "EVALUATION_TIMEOUT"])
@pytest.mark.parametrize("value", ["nan", "inf", "1e309", "0", "-1", "invalid"])
def test_invalid_timeout_stops_before_prepare_or_predict(tmp_path, run_job, option, value):
    result = run_job(**{option: value})
    assert result.returncode != 0
    assert result.stderr.startswith(f"{option} deve ser")
    assert not (tmp_path / "calls").exists()


def test_valid_timeouts_allow_resume(tmp_path, run_job):
    run = tmp_path / "runs/probe"
    run.mkdir(parents=True)
    plan = {
        "dataset": "olmocr-bench",
        "window_size": 1,
        "limit": 0,
        "seed": 42,
        "evaluator": {"commit": "test"},
    }
    (run / "plan.json").write_text(json.dumps(plan))
    (run / "inference.json").write_text("{}")
    result = run_job(TIMEOUT="0.5", EVALUATION_TIMEOUT="1e3")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "calls").read_text().splitlines() == ["predict", "evaluate", "compare"]
