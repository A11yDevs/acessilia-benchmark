"""Run Acessilia with validated requests, isolated storage and sealed evidence."""

import hashlib
import json
import os
import secrets
import shutil
import tempfile
from functools import partial
from pathlib import Path

from ..adapters import acessilia
from ..core.olmocr import DATASET as OLMOCR_DATASET
from ..core.runs import ISOLATED_CORE_CACHE, freeze_predictions, load_plan, prediction_lock
from ..core.workspace import Workspace
from ..io import digest, local_path, read, seal, verify_seal, write
from ..processes import ProcessTiming, git, run_logged, validate_timeout
from ..reporting import summarize_runtime
from .checkpoints import (
    checkpoint,
    checkpoint_pending,
    launch_receipt_path,
    recover_checkpoint,
    resolve_launch_checkpoint,
)
from .doctor import resolve_python
from .toolbox import check_toolbox, read_toolbox_settings


def predict(
    workspace: Workspace,
    name: str,
    repo: Path,
    python: Path | None,
    timeout: float = 1800,
    *,
    engine: str = "pipeline",
    provider: str | None = None,
    resume: bool = False,
) -> None:
    validate_timeout(timeout)
    destination, _ = load_plan(workspace, name)
    with prediction_lock(destination) as lock_fd:
        _predict(workspace, name, repo, python, timeout, engine, provider, resume, lock_fd)


def _predict(workspace, name, repo, python, timeout, engine, provider, resume, lock_fd):
    if engine not in {"pipeline", "structure"} or (provider and engine != "structure"):
        raise ValueError("Provider explícito requer --engine structure.")
    if engine == "structure" and not provider:
        raise ValueError("Engine structure requer --provider.")

    destination, plan = load_plan(workspace, name)
    if engine == "structure" and any(len(case["images"]) != 1 for case in plan["cases"]):
        raise ValueError("Engine structure requer casos de uma página; prepare --window-size 1.")
    if plan["fixture"]:
        raise ValueError("Rodada de autoverificação; crie outra para o Acessilia.")
    output = destination / "predictions"
    if output.exists() and not resume:
        raise ValueError("Previsões já existem; crie outra rodada para evitar mistura.")
    repo = repo.expanduser().resolve()
    selected, interpreter = resolve_python(repo, python)
    toolbox_settings = read_toolbox_settings(selected, repo)
    selected_providers = toolbox_settings.providers if engine == "pipeline" else (provider,)
    pinned_providers = toolbox_settings.pinned_providers if engine == "pipeline" else ()
    toolbox = check_toolbox(
        toolbox_settings.endpoints,
        selected_providers,
        toolbox_settings.api_key,
        pinned_providers,
    )
    if not toolbox["ok"]:
        failed_providers = [
            provider for provider, status in toolbox["providers"].items() if not status["ok"]
        ]
        detail = (
            " providers sem saúde: " + ", ".join(failed_providers)
            if failed_providers
            else " API Toolbox indisponível"
        )
        raise ValueError("Pré-verificação Toolbox falhou; execute doctor para detalhes." + detail)
    for case in plan["cases"]:
        request = local_path(destination / "requests", case["prediction"] + ".json")
        if read(request) != {"id": case["id"], "images": case["images"]}:
            raise ValueError(f"Request alterado: {case['id']}")
    system = {
        "repo": str(repo),
        "commit": git(repo, "rev-parse", "HEAD"),
        "dirty": bool(git(repo, "status", "--porcelain")),
        "diff_sha256": hashlib.sha256(git(repo, "diff", "HEAD").encode()).hexdigest(),
        "python": str(selected),
        "interpreter": interpreter,
        "toolbox_runtime": toolbox["identity"],
        "input_representation": (
            "original single-page PDF"
            if plan["dataset"] == OLMOCR_DATASET
            else "original image; lossless raster PDF for 2-page windows"
        ),
        "cache": (
            ISOLATED_CORE_CACHE
            if engine == "pipeline"
            else "external provider caches follow server configuration"
        ),
        "mode": "normal",
        "engine": engine,
        "provider": provider,
        "adapter_sha256": digest(Path(acessilia.__file__)),
        "source_sha256": {
            path.relative_to(repo).as_posix(): digest(path)
            for folder in ("backend", "libs", "scripts")
            for path in sorted((repo / folder).rglob("*.py"))
            if not any(
                part.startswith(".") or part == "__pycache__"
                for part in path.relative_to(repo).parts
            )
        },
        "configuration_sha256": {
            path.name: digest(path) for path in sorted(repo.glob(".env*")) if path.is_file()
        },
        "environment_sha256": hashlib.sha256(
            json.dumps(
                {
                    k: v
                    for k, v in os.environ.items()
                    if k.startswith(("TOOLBOX_", "PDDL_", "OPENROUTER_", "OLLAMA_", "AI_"))
                },
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        "pddl_execute_dry_run": False,
        "dependency_files": {
            path.name: digest(path)
            for path in (repo / "poetry.lock", repo / "uv.lock", repo / "pyproject.toml")
            if path.is_file()
        },
    }
    evidence_path = destination / "inference.json"
    previous = {}
    attempt = 1
    if resume:
        recover_checkpoint(destination)
        if not evidence_path.exists():
            if any(
                (destination / path).exists()
                for path in (
                    "inference.json.sha256",
                    "timings.jsonl",
                    "predictions",
                    "attempts",
                    "prediction-manifest.json",
                )
            ):
                raise ValueError("Evidência de inferência incompleta; restaure a rodada original.")
            if read(destination / "system.json") != system:
                raise ValueError("Core, ambiente ou configuração mudou; prepare outra rodada.")
            save_initial = {
                "status": "running",
                "cases": [],
                "plan_sha256": digest(destination / "plan.json"),
                "system_sha256": digest(destination / "system.json"),
                "attempt": 1,
            }
            checkpoint(destination, save_initial, seal_file=seal)
        verify_seal(evidence_path)
        evidence = read(evidence_path)
        if evidence.get("plan_sha256") != digest(destination / "plan.json"):
            raise ValueError("Inferência pertence a outro plano.")
        if read(destination / "system.json") != system:
            raise ValueError("Core, ambiente ou configuração mudou; prepare outra rodada.")
        if evidence.get("system_sha256") != digest(destination / "system.json"):
            raise ValueError("Evidência de sistema alterada.")
        rows = evidence["cases"]
        if [
            json.loads(line) for line in (destination / "timings.jsonl").read_text().splitlines()
        ] != rows:
            raise ValueError("Tempos divergentes da inferência.")
        previous = {row["id"]: row for row in rows}
        if len(previous) != len(rows) or not previous.keys() <= {c["id"] for c in plan["cases"]}:
            raise ValueError("Casos de inferência inválidos.")
        # A hard stop may have bypassed the final checkpoint.
        for row in rows:
            _mark_interrupted(row)
        for case in plan["cases"]:
            row = previous.get(case["id"], {})
            if row.get("status") == "ok":
                target = local_path(output, case["prediction"])
                if digest(target) != row.get("prediction_sha256"):
                    raise ValueError(f"Previsão alterada: {case['id']}")
                metadata = target.with_suffix(".metadata.json")
                if (digest(metadata) if metadata.is_file() else None) != row.get("metadata_sha256"):
                    raise ValueError(f"Metadados alterados: {case['id']}")
        if (destination / "prediction-manifest.json").exists():
            from ..core.runs import validate_predictions

            validate_predictions(destination, plan)
            print("Rodada já concluída e validada; nenhuma inferência repetida.")
            return
        prior_attempt = evidence.get("attempt", 1)
        has_prior_calls = any(row.get("attempts", 0) > 0 for row in rows)
        attempt = prior_attempt + 1 if has_prior_calls else prior_attempt
        if has_prior_calls:
            _archive_checkpoint(destination, prior_attempt)
    else:
        if evidence_path.exists() or checkpoint_pending(destination):
            raise ValueError("Inferência já iniciada; use --resume.")
        write(destination / "system.json", system)
    environment = os.environ.copy()
    environment.update(
        {
            "DATA_DIR": str(destination / "runtime/data"),
            "LOGS_DIR": str(destination / "runtime/logs"),
            "TEMP_DIR": str(destination / "runtime/tmp"),
            "PDDL_EXECUTE_DRY_RUN": "false",
        }
    )
    evidence = {
        "status": "running",
        "cases": list(previous.values()),
        "plan_sha256": digest(destination / "plan.json"),
        "system_sha256": digest(destination / "system.json"),
        "attempt": attempt,
    }
    completed = False

    def save_checkpoint(snapshot, token=None):
        checkpoint(destination, snapshot, seal_file=seal, launch_token=token)

    def confirm_launch(row, prior):
        row["launch_state"] = "launched"
        row["uncertain_attempts"] = prior.get("uncertain_attempts", 0)

    def save_started_checkpoint(snapshot, row, prior):
        if timing is not None:
            timing.launched = True
        confirm_launch(row, prior)
        save_checkpoint(snapshot)

    save_checkpoint(evidence)
    output.mkdir(exist_ok=resume)
    timing = None
    pending = None
    prior = {}
    launch_token = None
    try:
        for case in plan["cases"]:
            if previous.get(case["id"], {}).get("status") == "ok":
                continue
            target = local_path(output, case["prediction"])
            request = local_path(destination / "requests", case["prediction"] + ".json")
            log = local_path(destination / "logs" / str(attempt), case["prediction"] + ".log")
            command = [
                str(selected),
                str(Path(acessilia.__file__).resolve()),
                "--repo",
                str(repo),
                "--request",
                str(request),
                "--output",
                str(target),
                "--engine",
                engine,
            ]
            if provider:
                command += ["--provider", provider]
            target.unlink(missing_ok=True)
            target.with_suffix(".metadata.json").unlink(missing_ok=True)
            prior = previous.get(case["id"], {})
            row = {
                "id": case["id"],
                "pages": len(case["images"]),
                "status": "running",
                "seconds": prior.get("seconds", 0),
                "attempts": prior.get("attempts", 0) + 1,
                "uncertain_attempts": prior.get("uncertain_attempts", 0) + 1,
                "launch_state": "possibly_launched",
                "failed_attempts": prior.get("failed_attempts", 0),
                "failure_kinds": _accumulate_failure_kinds(prior, None),
            }
            # A durable intent precedes Popen. Its receipt means the command
            # may have launched, even if confirmation was interrupted.
            pending = list({**previous, case["id"]: row}.values())
            launch_token = secrets.token_hex(16)
            receipt = launch_receipt_path(destination, launch_token)
            receipt.parent.mkdir(exist_ok=True)
            # Persist the intent before Popen can create any child. The launch
            # wrapper writes a durable matching receipt before starting it.
            save_checkpoint({**evidence, "cases": pending}, launch_token)
            timing = ProcessTiming()
            result = run_logged(
                command,
                log,
                timeout=timeout,
                env=environment,
                timing=timing,
                on_started=partial(
                    save_started_checkpoint, {**evidence, "cases": pending}, row, prior
                ),
                pass_fds=(lock_fd,),
                launch_receipt=receipt,
                launch_token=launch_token,
            )
            if getattr(result, "launched", True):
                confirm_launch(row, prior)
            launched = resolve_launch_checkpoint(
                destination, launch_token, confirmed_launched=getattr(result, "launched", True)
            )
            if not launched:
                evidence["cases"] = list(previous.values())
                timing = None
                save_checkpoint(evidence)
                launch_token = None
                raise ValueError(
                    "Inferência interrompida antes do lançamento do subprocesso; "
                    "nenhuma tentativa foi contabilizada."
                )
            row["seconds"] = prior.get("seconds", 0) + result.seconds
            previous[case["id"]] = row
            evidence["cases"] = pending
            status = (
                "timeout"
                if result.timed_out
                else "ok"
                if result.returncode == 0 and target.is_file()
                else "failed"
            )
            if status != "ok":
                target.unlink(missing_ok=True)
                target.with_suffix(".metadata.json").unlink(missing_ok=True)
            failure = _classify_failure(log, result.timed_out) if status != "ok" else None
            row.update(
                {
                    "status": status,
                    "returncode": result.returncode,
                    "failed_attempts": row["failed_attempts"] + int(status != "ok"),
                    "failure_kind": failure,
                    "failure_kinds": _accumulate_failure_kinds(row, failure),
                    "prediction_sha256": digest(target) if status == "ok" else None,
                    "metadata_sha256": digest(target.with_suffix(".metadata.json"))
                    if status == "ok" and target.with_suffix(".metadata.json").is_file()
                    else None,
                }
            )
            save_checkpoint(evidence)
            timing = None
            launch_token = None
            print(f"{status}: {case['id']} ({result.seconds:.1f}s)", flush=True)
        load_plan(workspace, name)
        completed = len(evidence["cases"]) == len(plan["cases"]) and all(
            case["status"] == "ok" for case in evidence["cases"]
        )
    finally:
        # Recover even if Ctrl+C interrupted the return or the normal commit above.
        # Derive the total from the prior row so recovery cannot add time twice.
        launched = (
            resolve_launch_checkpoint(
                destination,
                launch_token,
                confirmed_launched=timing is not None and getattr(timing, "launched", False),
            )
            if launch_token is not None
            else False
        )
        if launched and pending is not None:
            evidence["cases"] = pending
            if timing is not None and timing.launched:
                confirm_launch(row, prior)
            if timing is not None and timing.seconds is not None:
                row["seconds"] = prior.get("seconds", 0) + timing.seconds
        elif not launched and pending is not None:
            evidence["cases"] = list(previous.values())
        for row in evidence["cases"]:
            _mark_interrupted(row, timed_out=timing is not None and timing.timed_out)
        evidence["status"] = "ok" if completed else "failed"
        save_checkpoint(evidence)
        summarize_runtime(destination, plan)
    if not completed:
        raise ValueError(
            "Inferência incompleta; consulte inference.json e logs. Não será pontuada."
        )
    freeze_predictions(destination, plan, {"kind": "acessilia", "label": system["commit"]})


def _archive_checkpoint(destination: Path, attempt: int) -> None:
    """Publish the previous checkpoint atomically, including on a repeated resume."""
    archives = destination / "attempts"
    archives.mkdir(exist_ok=True)
    archive = archives / str(attempt)
    names = ("inference.json", "inference.json.sha256", "timings.jsonl")
    if archive.exists():
        if any(
            not (archive / name).is_file() or digest(archive / name) != digest(destination / name)
            for name in names
        ):
            raise ValueError("Arquivo da tentativa anterior divergente.")
        return
    with tempfile.TemporaryDirectory(dir=archives) as temporary:
        stage = Path(temporary) / "checkpoint"
        stage.mkdir()
        for name in names:
            shutil.copyfile(destination / name, stage / name)
        stage.rename(archive)


def _mark_interrupted(row, *, timed_out=False):
    if row["status"] == "running":
        failure = "benchmark_timeout" if timed_out else "process_failed"
        row.update(
            status="timeout" if timed_out else "failed",
            returncode=None,
            failed_attempts=row["failed_attempts"] + 1,
            failure_kind=failure,
            failure_kinds=_accumulate_failure_kinds(row, failure),
            prediction_sha256=None,
            metadata_sha256=None,
        )


def _classify_failure(log: Path, timed_out: bool) -> str:
    """Classify failures by fixed signatures without persisting raw log text."""
    if timed_out:
        return "benchmark_timeout"
    try:
        content = log.read_text(encoding="utf-8", errors="replace").casefold()
    except OSError:
        return "process_failed"
    if any(
        marker in content
        for marker in (
            "toolboxtimeout",
            "providertimeouterror",
            "timeout do provedor",
            "provider timeout",
            "gateway deadline",
        )
    ):
        return "provider_timeout"
    if any(
        marker in content
        for marker in (
            "toolboxunavailable",
            "toolboxproviderunavailable",
            "providerunavailableerror",
            "provider unavailable",
            "toolbox unavailable",
            "provedor indisponível",
            "provedor indisponivel",
        )
    ):
        return "provider_unavailable"
    return "process_failed"


def _accumulate_failure_kinds(previous: dict, failure_kind: str | None) -> dict:
    """Retain category counts across resumes and ignore unknown historical keys."""
    allowed = {"benchmark_timeout", "provider_timeout", "provider_unavailable", "process_failed"}
    previous_kinds = previous.get("failure_kinds")
    legacy = not isinstance(previous_kinds, dict)
    if legacy:
        previous_kinds = {}
    counts = {
        kind: value
        for kind, value in previous_kinds.items()
        if kind in allowed and isinstance(value, int) and not isinstance(value, bool) and value >= 0
    }
    legacy_failures = previous.get("failed_attempts", 0)
    if legacy and isinstance(legacy_failures, int) and not isinstance(legacy_failures, bool):
        legacy_failures = max(0, legacy_failures)
        if previous.get("status") == "timeout":
            if legacy_failures > 0:
                counts["benchmark_timeout"] = 1
                legacy_failures -= 1
        if legacy_failures > 0:
            counts["process_failed"] = legacy_failures
    if failure_kind:
        counts[failure_kind] = counts.get(failure_kind, 0) + 1
    return counts
