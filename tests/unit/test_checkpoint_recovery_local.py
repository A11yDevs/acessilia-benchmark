"""Crash recovery and inherited-lock tests using real subprocesses."""

import fcntl
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from acessilia_benchmark import processes
from acessilia_benchmark.core.runs import (
    import_predictions,
    prediction_lock,
    prepare,
    validate_predictions,
)
from acessilia_benchmark.io import digest, read, verify_seal, write
from acessilia_benchmark.processes import ProcessResult, run_logged
from acessilia_benchmark.services import checkpoints, inference
from acessilia_benchmark.services.toolbox import ToolboxSettings


def _wait_for(path, timeout=5):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            pytest.fail(f"Arquivo não apareceu: {path}")
        time.sleep(0.01)


def _wait_for_unlock(destination):
    deadline = time.monotonic() + 5
    with (destination / ".inference.lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    pytest.fail("Filho não liberou o lock.")
                time.sleep(0.01)


def _mock_environment(monkeypatch):
    monkeypatch.setattr(
        inference,
        "read_toolbox_settings",
        lambda *_: ToolboxSettings(("http://toolbox.test",), ("docling",), "ollama", "key"),
    )
    monkeypatch.setattr(
        inference,
        "check_toolbox",
        lambda *_: {"ok": True, "providers": {"docling": {"ok": True}}, "identity": {}},
    )
    monkeypatch.setattr(inference, "resolve_python", lambda *_: (Path(sys.executable), {}))
    monkeypatch.setattr(inference, "git", lambda *args: "commit" if "rev-parse" in args else "")


@pytest.mark.parametrize("boundary", ["journal", "evidence", "before-seal", "seal", "timings"])
def test_sigkill_during_checkpoint_preserves_lock_and_recovers(
    workspace, dataset_factory, monkeypatch, tmp_path, boundary
):
    dataset_factory()
    destination, plan = prepare(workspace, "omnidocbench", "crash", workspace.data, 1, 42)
    started = tmp_path / "started"
    _mock_environment(monkeypatch)

    def kill_parent_before_release():
        os.kill(os.getpid(), signal.SIGKILL)

    def worker():
        original_write = checkpoints.write
        original_seal = inference.seal
        original_atomic = checkpoints._atomic_bytes

        def interrupt_write(path, value):
            original_write(path, value)
            if boundary == "journal" and path.name == ".inference-checkpoint.json":
                if value["payload"]["snapshot"]["cases"]:
                    kill_parent_before_release()
            if boundary == "evidence" and path.name == "inference.json":
                if any(row["status"] == "running" for row in value["cases"]):
                    kill_parent_before_release()

        def interrupt_seal(path):
            running = any(row["status"] == "running" for row in read(path)["cases"])
            if running and boundary == "before-seal":
                kill_parent_before_release()
            original_seal(path)
            if running and boundary == "seal":
                kill_parent_before_release()

        def interrupt_atomic(path, data):
            original_atomic(path, data)
            if boundary == "journal" and path.name == ".inference-checkpoint.json":
                payload = read(path)
                if payload["payload"]["snapshot"]["cases"]:
                    kill_parent_before_release()
            if boundary == "timings" and path.name == "timings.jsonl" and data:
                kill_parent_before_release()

        def launch(command, log, **kwargs):
            code = "import pathlib,sys,time; pathlib.Path(sys.argv[1]).touch()"
            return run_logged([sys.executable, "-c", code, str(started)], log, **kwargs)

        checkpoints.write = interrupt_write
        checkpoints._atomic_bytes = interrupt_atomic
        inference.seal = interrupt_seal
        inference.run_logged = launch
        inference.predict(
            workspace, "crash", tmp_path, None, engine="structure", provider="docling"
        )

    process = multiprocessing.get_context("fork").Process(target=worker)
    process.start()
    process.join(timeout=10)
    try:
        assert process.exitcode == -signal.SIGKILL
        assert not started.exists()
    finally:
        if process.is_alive():
            process.kill()
            process.join()
    _wait_for_unlock(destination)

    def finish(command, log, **kwargs):
        kwargs["on_started"]()
        target = Path(command[command.index("--output") + 1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("new prediction", encoding="utf-8")
        return ProcessResult(0, 2)

    monkeypatch.setattr(inference, "run_logged", finish)
    inference.predict(
        workspace, "crash", tmp_path, None, resume=True, engine="structure", provider="docling"
    )
    verify_seal(destination / "inference.json")
    validate_predictions(destination, plan)
    row = read(destination / "inference.json")["cases"][0]
    assert row["status"] == "ok"
    assert row["attempts"] == 1
    assert row["failed_attempts"] == 0
    assert row["failure_kinds"] == {}
    assert row["seconds"] == 2
    assert (
        destination / "predictions" / plan["cases"][0]["prediction"]
    ).read_text() == "new prediction"
    assert not (destination / ".inference-checkpoint.json").exists()


def test_crash_after_receipt_waits_for_orphan_and_counts_attempt(
    workspace, dataset_factory, monkeypatch, tmp_path
):
    dataset_factory()
    destination, plan = prepare(workspace, "omnidocbench", "orphan", workspace.data, 1, 42)
    _mock_environment(monkeypatch)
    started, release = (tmp_path / name for name in ("started", "release"))

    def worker():
        def launch(command, log, **kwargs):
            target = command[command.index("--output") + 1]
            code = (
                "import os,pathlib,sys,time; a,b,c=map(pathlib.Path,sys.argv[1:4]); "
                "a.touch(); end=time.monotonic()+8; "
                "exec('while not b.exists() and time.monotonic()<end: time.sleep(.01)'); "
                "c.parent.mkdir(parents=True,exist_ok=True); c.write_text('orphan output'); "
                "pathlib.Path(str(c)+'.done').touch()"
            )
            return run_logged(
                [
                    sys.executable,
                    "-c",
                    code,
                    str(started),
                    str(release),
                    target,
                ],
                log,
                **kwargs,
            )

        inference.run_logged = launch
        inference.predict(
            workspace, "orphan", tmp_path, None, engine="structure", provider="docling"
        )

    process = multiprocessing.get_context("fork").Process(target=worker)
    process.start()
    _wait_for(started)
    deadline = time.monotonic() + 5
    while (destination / ".inference-checkpoint.json").exists():
        if time.monotonic() >= deadline:
            process.kill()
            process.join()
            pytest.fail("Checkpoint pós-lançamento não terminou.")
        time.sleep(0.01)
    os.kill(process.pid, signal.SIGKILL)
    process.join(timeout=10)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("Worker não terminou após o filho matar o pai.")
    assert process.exitcode == -signal.SIGKILL
    with pytest.raises(ValueError, match="Outra inferência"):
        inference.predict(
            workspace, "orphan", tmp_path, None, resume=True, engine="structure", provider="docling"
        )
    release.touch()
    _wait_for(Path(str(destination / "predictions" / plan["cases"][0]["prediction"]) + ".done"))
    _wait_for_unlock(destination)

    def finish(command, log, **kwargs):
        kwargs["on_started"]()
        target = Path(command[command.index("--output") + 1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("new prediction", encoding="utf-8")
        return ProcessResult(0, 2)

    monkeypatch.setattr(inference, "run_logged", finish)
    inference.predict(
        workspace, "orphan", tmp_path, None, resume=True, engine="structure", provider="docling"
    )
    validate_predictions(destination, plan)
    row = read(destination / "inference.json")["cases"][0]
    assert row["status"] == "ok"
    assert row["attempts"] == 2
    assert row["failed_attempts"] == 1
    assert row["failure_kinds"] == {"process_failed": 1}


def test_crashes_before_and_after_receipt_preserve_uncertainty_across_resumes(
    workspace, dataset_factory, monkeypatch, tmp_path
):
    dataset_factory()
    destination, plan = prepare(workspace, "omnidocbench", "uncertain", workspace.data, 1, 42)
    _mock_environment(monkeypatch)

    def crash_worker(write_receipt, resume):
        def launch(command, log, **kwargs):
            if write_receipt:
                checkpoints._atomic_bytes(kwargs["launch_receipt"], kwargs["launch_token"].encode())
            # Simulate interruption before an exec confirmation is persisted.
            os.kill(os.getpid(), signal.SIGKILL)

        inference.run_logged = launch
        inference.predict(
            workspace,
            "uncertain",
            tmp_path,
            None,
            resume=resume,
            engine="structure",
            provider="docling",
        )

    for index, write_receipt in enumerate((False, True, True)):
        process = multiprocessing.get_context("fork").Process(
            target=crash_worker, args=(write_receipt, index > 0)
        )
        process.start()
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join()
            pytest.fail("Worker não atingiu o lançamento.")
        assert process.exitcode == -signal.SIGKILL
        with prediction_lock(destination):
            checkpoints.recover_checkpoint(destination)
            recovered = read(destination / "inference.json")
            checkpoints.recover_checkpoint(destination)
            assert read(destination / "inference.json") == recovered
        if not write_receipt:
            assert recovered["cases"] == []
        else:
            row = recovered["cases"][0]
            assert row["launch_state"] == "possibly_launched"
            assert row["attempts"] == row["uncertain_attempts"] == index

    def finish(command, log, **kwargs):
        kwargs["on_started"]()
        target = Path(command[command.index("--output") + 1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("new prediction", encoding="utf-8")
        return ProcessResult(0, 2)

    monkeypatch.setattr(inference, "run_logged", finish)
    inference.predict(
        workspace, "uncertain", tmp_path, None, resume=True, engine="structure", provider="docling"
    )
    validate_predictions(destination, plan)
    row = read(destination / "inference.json")["cases"][0]
    assert row["status"] == "ok"
    assert row["launch_state"] == "launched"
    assert row["attempts"] == 3
    assert row["uncertain_attempts"] == 2
    assert row["failed_attempts"] == 2
    assert row["failure_kinds"] == {"process_failed": 2}


def test_import_refuses_pending_checkpoint(tmp_path, workspace, dataset_factory):
    dataset_factory()
    destination, plan = prepare(workspace, "omnidocbench", "import-pending", workspace.data, 1, 42)
    write(destination / ".inference-checkpoint.json", {"pending": True})
    source = tmp_path / "source"
    for case in plan["cases"]:
        target = source / case["prediction"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("prediction", encoding="utf-8")
    with pytest.raises(ValueError, match="Checkpoint de inferência pendente"):
        import_predictions(workspace, "import-pending", source, "external")


def test_import_refuses_initialized_inference_without_pending_journal(
    tmp_path, workspace, dataset_factory
):
    dataset_factory()
    destination, plan = prepare(
        workspace, "omnidocbench", "import-initialized", workspace.data, 1, 42
    )
    write(destination / "system.json", {"id": "system"})
    checkpoints.checkpoint(
        destination,
        {
            "status": "running",
            "cases": [],
            "plan_sha256": digest(destination / "plan.json"),
            "system_sha256": digest(destination / "system.json"),
            "attempt": 1,
        },
    )
    assert not (destination / ".inference-checkpoint.json").exists()
    verify_seal(destination / "inference.json")

    source = tmp_path / "source-initialized"
    for case in plan["cases"]:
        target = source / case["prediction"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("prediction", encoding="utf-8")

    with pytest.raises(ValueError, match="Inferência já inicializada"):
        import_predictions(workspace, "import-initialized", source, "external")

    assert not (destination / "predictions").exists()
    assert not (destination / "prediction-manifest.json").exists()


def test_receipt_commit_executes_even_when_ack_reader_is_gone(tmp_path):
    receipt = tmp_path / "receipt"
    marker = tmp_path / "executed"
    ack_read, ack_write = os.pipe()
    os.close(ack_read)
    command = [
        sys.executable,
        "-c",
        "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()",
        str(marker),
    ]
    wrapper = [
        sys.executable,
        "-c",
        processes._RECEIPT_LAUNCHER,
        str(time.perf_counter() + 5),
        str(receipt),
        "a" * 32,
        str(ack_write),
        json.dumps(command),
        json.dumps([]),
        str(os.getpid()),
    ]
    child = subprocess.Popen(
        wrapper,
        start_new_session=True,
        pass_fds=(ack_write,),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.close(ack_write)
    assert child.wait(timeout=5) == 0
    assert receipt.read_text() == "a" * 32
    assert marker.exists()


def test_receipt_ack_supports_high_file_descriptors(tmp_path):
    ack_read, ack_write = os.pipe()
    high_ack_read = fcntl.fcntl(ack_read, fcntl.F_DUPFD, 1024)
    receipt = tmp_path / "receipt"
    receipt.write_text("b" * 32)
    os.write(ack_write, b"\x01")
    try:
        assert processes._wait_for_receipt(
            receipt, "b" * 32, time.perf_counter() + 1, high_ack_read
        )
    finally:
        os.close(ack_read)
        os.close(high_ack_read)
        os.close(ack_write)


def test_resume_refuses_missing_evidence_with_other_artifacts(
    workspace, dataset_factory, monkeypatch, tmp_path
):
    dataset_factory()
    destination, _ = prepare(workspace, "omnidocbench", "missing-evidence", workspace.data, 1, 42)
    _mock_environment(monkeypatch)

    def fail(command, log, **kwargs):
        kwargs["on_started"]()
        return ProcessResult(1, 1)

    monkeypatch.setattr(inference, "run_logged", fail)
    with pytest.raises(ValueError, match="incompleta"):
        inference.predict(
            workspace, "missing-evidence", tmp_path, None, engine="structure", provider="docling"
        )
    (destination / "inference.json").unlink()
    with pytest.raises(ValueError, match="Evidência de inferência incompleta"):
        inference.predict(
            workspace,
            "missing-evidence",
            tmp_path,
            None,
            resume=True,
            engine="structure",
            provider="docling",
        )


def test_first_journal_requires_resume_and_preserves_original_system(
    workspace, dataset_factory, monkeypatch, tmp_path
):
    dataset_factory()
    destination, plan = prepare(workspace, "omnidocbench", "first", workspace.data, 1, 42)
    _mock_environment(monkeypatch)

    def worker():
        original_atomic = checkpoints._atomic_bytes

        def crash_after_journal(path, data):
            original_atomic(path, data)
            if path.name == ".inference-checkpoint.json":
                os.kill(os.getpid(), signal.SIGKILL)

        checkpoints._atomic_bytes = crash_after_journal
        inference.predict(
            workspace, "first", tmp_path, None, engine="structure", provider="docling"
        )

    process = multiprocessing.get_context("fork").Process(target=worker)
    process.start()
    process.join(timeout=10)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("Worker não atingiu o journal.")
    assert process.exitcode == -signal.SIGKILL
    assert not (destination / "inference.json").exists()
    original_system = (destination / "system.json").read_bytes()
    original_git = inference.git
    monkeypatch.setattr(inference, "git", lambda *args: "changed" if "rev-parse" in args else "")
    with pytest.raises(ValueError, match="use --resume"):
        inference.predict(
            workspace, "first", tmp_path, None, engine="structure", provider="docling"
        )
    assert (destination / "system.json").read_bytes() == original_system
    monkeypatch.setattr(inference, "git", original_git)

    def finish(command, log, **kwargs):
        kwargs["on_started"]()
        target = Path(command[command.index("--output") + 1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("prediction", encoding="utf-8")
        return ProcessResult(0, 2)

    monkeypatch.setattr(inference, "run_logged", finish)
    inference.predict(
        workspace, "first", tmp_path, None, resume=True, engine="structure", provider="docling"
    )
    validate_predictions(destination, plan)
    assert (destination / "system.json").read_bytes() == original_system


def test_sigkill_before_journal_rename_has_no_child_and_resume_recovers(
    workspace, dataset_factory, monkeypatch, tmp_path
):
    dataset_factory()
    destination, plan = prepare(workspace, "omnidocbench", "rename", workspace.data, 1, 42)
    _mock_environment(monkeypatch)
    marker = tmp_path / "child-started"

    def worker():
        def crash_before_rename(path, data):
            if path.name == ".inference-checkpoint.json":
                temporary = path.parent / ".inference-checkpoint.json.tmp-probe"
                with temporary.open("wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.kill(os.getpid(), signal.SIGKILL)
            raise AssertionError("No próximo artefato deveria ser escrito.")

        checkpoints._atomic_bytes = crash_before_rename
        inference.predict(
            workspace, "rename", tmp_path, None, engine="structure", provider="docling"
        )

    process = multiprocessing.get_context("fork").Process(target=worker)
    process.start()
    process.join(timeout=10)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("Worker não terminou antes do rename.")
    assert process.exitcode == -signal.SIGKILL
    assert not (destination / "inference.json").exists()
    assert (destination / ".inference-checkpoint.json.tmp-probe").exists()

    def finish(command, log, **kwargs):
        kwargs["on_started"]()
        target = Path(command[command.index("--output") + 1])
        marker.touch()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("prediction", encoding="utf-8")
        return ProcessResult(0, 1)

    monkeypatch.setattr(inference, "run_logged", finish)
    inference.predict(
        workspace, "rename", tmp_path, None, resume=True, engine="structure", provider="docling"
    )
    assert marker.exists()
    assert not (destination / ".inference-checkpoint.json.tmp-probe").exists()
    validate_predictions(destination, plan)


def test_recovery_rejects_modified_journal_or_unrelated_artifact(tmp_path):
    write(tmp_path / "plan.json", {"id": "plan"})
    write(tmp_path / "system.json", {"id": "system"})
    snapshot = {
        "status": "running",
        "cases": [{"id": "case", "status": "running"}],
        "plan_sha256": digest(tmp_path / "plan.json"),
        "system_sha256": digest(tmp_path / "system.json"),
    }

    def fail_seal(_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        checkpoints.checkpoint(tmp_path, snapshot, seal_file=fail_seal)
    journal = tmp_path / ".inference-checkpoint.json"
    saved = journal.read_bytes()
    record = read(journal)
    record["payload"]["snapshot"]["status"] = "ok"
    write(journal, record)
    with pytest.raises(ValueError, match="Journal.*alterado"):
        checkpoints.recover_checkpoint(tmp_path)
    journal.write_bytes(saved)
    (tmp_path / "timings.jsonl").write_text("unrelated\n")
    with pytest.raises(ValueError, match="divergente"):
        checkpoints.recover_checkpoint(tmp_path)
    (tmp_path / "timings.jsonl").unlink()
    checkpoints.recover_checkpoint(tmp_path)
    verify_seal(tmp_path / "inference.json")
    assert read(tmp_path / "inference.json") == snapshot


def test_archiving_can_be_repeated_without_overwriting_evidence(tmp_path):
    write(tmp_path / "plan.json", {"id": "plan"})
    write(tmp_path / "system.json", {"id": "system"})
    checkpoints.checkpoint(
        tmp_path,
        {
            "cases": [],
            "plan_sha256": digest(tmp_path / "plan.json"),
            "system_sha256": digest(tmp_path / "system.json"),
        },
    )
    inference._archive_checkpoint(tmp_path, 1)
    archive = tmp_path / "attempts/1"
    original = (archive / "inference.json").read_bytes()
    inference._archive_checkpoint(tmp_path, 1)
    assert (archive / "inference.json").read_bytes() == original
    (archive / "timings.jsonl").write_text("alterado\n")
    with pytest.raises(ValueError, match="Arquivo da tentativa anterior divergente"):
        inference._archive_checkpoint(tmp_path, 1)
    assert (archive / "timings.jsonl").read_text() == "alterado\n"
