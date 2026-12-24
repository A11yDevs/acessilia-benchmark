"""Execute pinned official evaluators against complete predictions."""

import hashlib
import json
import os
import re
import subprocess
import tempfile
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

from ..core.olmocr import DATASET as OLMOCR_DATASET
from ..core.runs import evaluation_binding, load_plan, validate_predictions
from ..core.workspace import Workspace
from ..io import digest, read, seal, write
from ..processes import run_logged
from ..reporting import summarize, summarize_runtime
from . import olmocr
from .render_tools import environment as render_environment
from .runtime import (
    evaluator,
    export_olmocr,
    olmocr_environment,
    olmocr_python,
    runtime_versions,
    uv_environment,
)


def olmocr_cache_home(workspace, commit, versions):
    # Ai2 stores KaTeX results under Path.home(), ignoring XDG_CACHE_HOME.
    identity = json.dumps([commit, versions], sort_keys=True).encode()
    return workspace.root / "vendor/olmocr-cache" / hashlib.sha256(identity).hexdigest()


def config_for(destination, plan, profile):
    metrics = {
        "text_block": {"metric": ["Edit_dist"]},
        "display_formula": {
            "metric": ["Edit_dist"] + (["CDM"] if profile == "full" else []),
            "cdm_workers": 1,
        },
        "table": {"metric": ["TEDS", "Edit_dist"], "teds_workers": 1},
        "reading_order": {"metric": ["Edit_dist"]},
    }
    dr = plan["dataset"] == "drdocbench-dev"
    ground_truth = (
        str(Path(plan["snapshot"]) / "dev") if dr else str(destination / "ground-truth.json")
    )
    return {
        "end2end_eval": {
            "metrics": metrics,
            "dataset": {
                "dataset_name": "multipage_end2end_dataset" if dr else "end2end_dataset",
                "ground_truth": {"data_path": ground_truth},
                "prediction": {"data_path": str(destination / "predictions")},
                "match_method": "quick_match",
                "match_workers": 1,
                "quick_match_truncated_timeout_sec": 300,
                "match_timeout_sec": 420,
                "timeout_fallback_max_chunk_span": 10,
                "timeout_fallback_order_penalty": 0.1,
            },
        }
    }


def evaluate(workspace: Workspace, name, profile="auto", timeout: float = 1800):
    if profile not in {"auto", "basic", "full", "runtime"}:
        raise ValueError("Perfil inválido; use auto, basic, full ou runtime.")
    if not 0 < timeout < float("inf"):
        raise ValueError("Timeout deve ser positivo e finito.")
    destination, plan = load_plan(workspace, name, check_lock=profile != "runtime")
    if profile == "auto":
        profile = "full" if plan["evaluator"] else "runtime"
    if profile == "runtime":
        summarize_runtime(destination, plan)
        print(f"Relatório de execução → {destination / 'runtime-report/report.md'}")
        return
    if plan["evaluator"] is None:
        raise ValueError("Dataset sem referências; use evaluate --profile runtime.")
    if plan["environment_lock_sha256"] is None:
        raise ValueError(
            "Rodada runtime sem lock do avaliador. Execute setup e prepare uma nova rodada."
        )
    hashes = validate_predictions(destination, plan)
    binding = evaluation_binding(destination, plan, profile)
    repo, spec = evaluator(workspace, plan["dataset"])
    ai2 = plan["dataset"] == OLMOCR_DATASET
    if ai2:
        env = olmocr_environment(workspace)
    else:
        if not workspace.evaluation_python.is_file():
            raise ValueError("Ambiente do avaliador ausente; execute setup.")
        subprocess.run(
            [
                "uv",
                "sync",
                "--project",
                str(workspace.root / "evaluation"),
                "--frozen",
                "--offline",
                "--quiet",
            ],
            check=True,
            env=uv_environment(workspace),
        )
        env = render_environment(workspace) if profile == "full" else os.environ.copy()
    versions = runtime_versions(workspace, profile, plan["dataset"], env=env)
    if ai2:
        env["HOME"] = str(olmocr_cache_home(workspace, spec["commit"], versions))
    artifacts = destination / profile
    if artifacts.exists():
        raise ValueError("Avaliação já existe; preserve os artefatos e use uma nova rodada.")
    artifacts.mkdir()
    env.update(
        {
            "HF_HOME": str(workspace.root / "data/.cache/huggingface-eval"),
            "XDG_CACHE_HOME": str(workspace.root / "data/.cache"),
            "MPLCONFIGDIR": str(workspace.root / "data/.cache/matplotlib"),
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    metadata = {
        "profile": profile,
        "fixture": plan["fixture"],
        "evaluator": spec,
        "runtime_versions": versions,
        "benchmark_source_sha256": {
            path.relative_to(workspace.root).as_posix(): digest(path)
            for path in (workspace.root / "src/acessilia_benchmark").rglob("*.py")
        },
        "predictions_sha256": hashes,
        "evaluation_binding": binding,
        "environment_lock_sha256": plan["environment_lock_sha256"],
        "started_at": datetime.now(UTC).isoformat(),
        "status": "running",
    }
    write(artifacts / "execution.json", metadata)
    try:
        with ExitStack() as stack:
            if ai2:
                stage = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=artifacts)))
                source = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=artifacts)))
                export_olmocr(repo, spec["commit"], source)
                env["PYTHONPATH"] = str(source)
                tests = olmocr.stage_inputs(destination, plan, stage)
                write(
                    artifacts / "config.json",
                    {"expected_tests_by_group": olmocr.group_counts(tests)},
                )
                command = olmocr.command_for(workspace, spec, stage, artifacts)
            else:
                (artifacts / "result").mkdir()
                write(artifacts / "config.json", config_for(destination, plan, profile))
                command = [
                    str(workspace.evaluation_python),
                    str(repo / spec["entrypoint"]),
                    "--config",
                    str(artifacts / "config.json"),
                ]
                if plan["dataset"] == "drdocbench-dev":
                    command += ["--save_name", "benchmark"]
            metadata["command"] = command
            write(artifacts / "execution.json", metadata)
            if ai2:
                olmocr.preflight(olmocr_python(workspace), artifacts, env)
            result = run_logged(
                command, artifacts / "evaluator.log", cwd=artifacts, env=env, timeout=timeout
            )
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        metadata.update(status="failed", failure_kind="evaluator_launch", error=str(error))
        write(artifacts / "execution.json", metadata)
        seal(artifacts / "execution.json")
        raise ValueError(
            f"Não foi possível iniciar o avaliador: {error}. Consulte execution.json."
        ) from error
    metadata.update(
        seconds=result.seconds, returncode=result.returncode, timed_out=result.timed_out
    )
    metric_files = list((artifacts / "result").glob("*_metric_result.json"))
    if result.returncode != 0 or result.timed_out or (not ai2 and len(metric_files) != 1):
        metadata["status"] = "failed"
        metadata["failure_kind"] = (
            "evaluator_timeout"
            if result.timed_out
            else "evaluator_process"
            if result.returncode != 0
            else "evaluator_output_invalid"
        )
        write(artifacts / "execution.json", metadata)
        seal(artifacts / "execution.json")
        raise ValueError(f"Avaliador falhou; consulte {artifacts / 'evaluator.log'}")
    try:
        load_plan(workspace, name)
        validate_predictions(destination, plan)
        if ai2:
            olmocr.summarize(destination, plan, artifacts, tests, profile, binding)
        else:
            metrics = read(metric_files[0])
            validate_metrics(artifacts, metrics)
            if profile == "full":
                validate_cdm(artifacts, metrics)
            summarize(destination, plan, artifacts, metrics, profile, evaluation_binding=binding)
        seal(artifacts / "summary.json")
        metadata["artifacts_sha256"] = {
            path.relative_to(artifacts).as_posix(): digest(path)
            for path in sorted(artifacts.rglob("*.json"))
            if path.name != "execution.json"
        }
        metadata["artifacts_sha256"]["report.html"] = digest(artifacts / "report.html")
        if ai2:
            for filename in (
                "failed-tests.jsonl",
                "report.md",
                "evaluator.log",
                "evaluator-preflight.log",
            ):
                if (artifacts / filename).is_file():
                    metadata["artifacts_sha256"][filename] = digest(artifacts / filename)
        metadata["status"] = "ok"
        write(artifacts / "execution.json", metadata)
    except (ValueError, OSError, KeyError) as error:
        metadata.update(status="failed", failure_kind="evaluation_validation", error=str(error))
        write(artifacts / "execution.json", metadata)
        seal(artifacts / "execution.json")
        raise
    seal(artifacts / "execution.json")
    summary = read(artifacts / "summary.json")
    if summary.get("overall") is not None:
        if ai2:
            print(f"Score oficial Ai2: {summary['overall']:.1f}%")
        else:
            print(f"Overall local: {summary['overall']:.4f}")
    print(f"Avaliação concluída → {artifacts / 'report.md'}")


def validate_metrics(artifacts, metrics):
    if not isinstance(metrics, dict):
        raise ValueError("Métricas oficiais inválidas: esperado um objeto JSON.")
    components = ("text_block", "table", "display_formula", "reading_order")
    for component in components:
        if not isinstance(metrics.get(component), dict) or not isinstance(
            metrics[component].get("all"), dict
        ):
            raise ValueError(f"Métricas oficiais incompletas: {component}")
        files = list((artifacts / "result").glob(f"*_{component}_result.json"))
        rows = read(files[0]) if len(files) == 1 else None
        if not isinstance(rows, list) or any(
            not isinstance(row, dict)
            or (row.get("metric") is not None and not isinstance(row["metric"], dict))
            for row in rows
        ):
            raise ValueError(f"Pares de blocos oficiais ausentes/inválidos: {component}")


def validate_cdm(artifacts, metrics):
    """Official evaluators can return zero after missing runtime dependencies."""
    log = (artifacts / "evaluator.log").read_text(encoding="utf-8", errors="replace")
    failures = re.compile(
        r"Cannot find module|CDM sample failed|generated an exception|"
        r"File [`'][^\n]+\.(?:sty|cls)['`] not found|"
        r"font [^\n]+ cannot be found|magick: [^\n]*(?:not found|no decode delegate)",
        re.IGNORECASE,
    )
    if failures.search(log):
        raise ValueError("CDM contém falhas de execução/renderização; consulte evaluator.log.")
    formulas = list((artifacts / "result").glob("*_display_formula_result.json"))
    if formulas and read(formulas[0]) and "CDM" not in metrics["display_formula"]["all"]:
        raise ValueError("CDM ausente apesar de haver fórmulas pontuadas.")
    if formulas:
        required = sum(bool(str(row.get("gt", "")).strip()) for row in read(formulas[0]))
        rendered = list((artifacts / "result").glob("*/CDM/gt/bbox/*.jsonl"))
        if required and len(rendered) < required:
            raise ValueError(
                "CDM não renderizou todas as fórmulas de referência; resultado inválido."
            )
