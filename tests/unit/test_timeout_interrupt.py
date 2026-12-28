"""Preserve benchmark timeout evidence when checkpointing is interrupted."""

import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

import acessilia_benchmark.processes as processes
from acessilia_benchmark.core.runs import prepare
from acessilia_benchmark.io import read, seal
from acessilia_benchmark.processes import ProcessResult, run_logged
from acessilia_benchmark.services import inference
from acessilia_benchmark.services.toolbox import ToolboxSettings


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("interruption", ["checkpoint", "finalization"])
def test_timeout_survives_keyboard_interrupt(
    workspace, dataset_factory, monkeypatch, retry, interruption
):
    dataset_factory()
    destination, plan = prepare(workspace, "omnidocbench", "timeout", workspace.data, 1, 42)
    settings = ToolboxSettings(("http://toolbox.test",), ("docling",), "ollama")
    monkeypatch.setattr(inference, "resolve_python", lambda *_: (Path(sys.executable), {}))
    monkeypatch.setattr(inference, "git", lambda *args: "commit" if "rev-parse" in args else "")
    monkeypatch.setattr(inference, "read_toolbox_settings", lambda *_: settings)
    monkeypatch.setattr(inference, "check_toolbox", lambda *_: {"ok": True, "identity": {}})

    finished = False
    calls = 0

    def run(command, log, **kwargs):
        nonlocal calls, finished
        calls += 1
        if retry and calls == 1:
            kwargs["on_started"]()
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("ToolboxTimeout: gateway deadline", encoding="utf-8")
            return ProcessResult(1, 1.25)
        if calls > 1 + int(retry):
            target = Path(command[command.index("--output") + 1])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("prediction", encoding="utf-8")
            return ProcessResult(0, 2)
        kwargs["timeout"] = 0.4
        result = run_logged([sys.executable, "-c", "import time; time.sleep(10)"], log, **kwargs)
        finished = True
        return result

    monkeypatch.setattr(inference, "run_logged", run)
    args = dict(engine="structure", provider="docling")
    if retry:
        with pytest.raises(ValueError, match="incompleta"):
            inference.predict(workspace, "timeout", workspace.root, None, **args)

    def interrupt_seal(path):
        seal(path)
        rows = read(path)["cases"]
        if any(row["status"] == "running" for row in rows):
            running_seals.append(None)
            # Inference records its durable intent before Popen. The runner's
            # post-receipt checkpoint is the second running snapshot and is
            # the point where a timeout can overlap persistence.
            if len(running_seals) % 2 == 0:
                # The supervisor enforces the timeout while checkpointing.
                time.sleep(0.6)
                raise KeyboardInterrupt

    original_unlink = Path.unlink
    running_seals = []

    def interrupt_unlink(path, *args, **kwargs):
        if finished and destination / "predictions" in path.parents:
            raise KeyboardInterrupt
        return original_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        if interruption == "checkpoint":
            patch.setattr(inference, "seal", interrupt_seal)
        else:
            patch.setattr(Path, "unlink", interrupt_unlink)
        with pytest.raises(KeyboardInterrupt):
            inference.predict(workspace, "timeout", workspace.root, None, resume=retry, **args)

    row = read(destination / "inference.json")["cases"][0]
    assert row["id"] == plan["cases"][0]["id"]
    assert row["status"] == "timeout"
    assert row["failure_kind"] == "benchmark_timeout"
    assert row["failure_kinds"] == {
        "benchmark_timeout": 1,
        **({"provider_timeout": 1} if retry else {}),
    }
    assert row["failed_attempts"] == row["attempts"] == 1 + int(retry)
    assert row["seconds"] > (1.25 if retry else 0)
    assert not (destination / "prediction-manifest.json").exists()

    inference.predict(workspace, "timeout", workspace.root, None, resume=True, **args)
    completed = read(destination / "inference.json")["cases"][0]
    assert completed["status"] == "ok"
    assert completed["failure_kinds"] == row["failure_kinds"]
    assert completed["failed_attempts"] == 1 + int(retry)


def test_receipt_ack_preserves_interrupted_attempt_without_timing(
    workspace, dataset_factory, monkeypatch
):
    dataset_factory()
    destination, plan = prepare(workspace, "omnidocbench", "receipt-ack", workspace.data, 1, 42)
    settings = ToolboxSettings(("http://toolbox.test",), ("docling",), "ollama")
    monkeypatch.setattr(inference, "resolve_python", lambda *_: (Path(sys.executable), {}))
    monkeypatch.setattr(inference, "git", lambda *args: "commit" if "rev-parse" in args else "")
    monkeypatch.setattr(inference, "read_toolbox_settings", lambda *_: settings)
    monkeypatch.setattr(inference, "check_toolbox", lambda *_: {"ok": True, "identity": {}})

    interrupted_at_ack = []
    previous_trace = sys.gettrace()

    def interrupt_after_ack(frame, event, arg):
        timing = frame.f_locals.get("timing")
        if (
            frame.f_code is processes.run_logged.__code__
            and event == "line"
            and frame.f_locals.get("confirmed_launch") is True
            and timing is not None
        ):
            receipt = frame.f_locals["receipt_path"]
            token = frame.f_locals["launch_token"]
            assert receipt.is_file() and receipt.read_text(encoding="ascii") == token
            assert timing.seconds is None
            interrupted_at_ack.append(True)
            raise KeyboardInterrupt
        return interrupt_after_ack

    try:
        with pytest.raises(KeyboardInterrupt):
            sys.settrace(interrupt_after_ack)
            inference.predict(
                workspace,
                "receipt-ack",
                workspace.root,
                None,
                timeout=5,
                engine="structure",
                provider="docling",
            )
    finally:
        sys.settrace(previous_trace)

    assert interrupted_at_ack == [True]
    row = read(destination / "inference.json")["cases"][0]
    assert row["id"] == plan["cases"][0]["id"]
    assert row["status"] == "failed"
    assert row["attempts"] == row["failed_attempts"] == 1
    assert row["failure_kind"] == "process_failed"
    assert row["failure_kinds"] == {"process_failed": 1}
    assert row["seconds"] >= 0
    assert not (destination / "prediction-manifest.json").exists()

    def complete(command, log, **kwargs):
        kwargs["on_started"]()
        kwargs["timing"].seconds = 2
        target = Path(command[command.index("--output") + 1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("prediction", encoding="utf-8")
        return ProcessResult(0, 2)

    monkeypatch.setattr(inference, "run_logged", complete)
    inference.predict(
        workspace,
        "receipt-ack",
        workspace.root,
        None,
        resume=True,
        engine="structure",
        provider="docling",
    )
    completed = read(destination / "inference.json")["cases"][0]
    assert completed["status"] == "ok"
    assert completed["attempts"] == 2
    assert completed["failed_attempts"] == 1
    assert completed["failure_kinds"] == {"process_failed": 1}
    assert completed["seconds"] == row["seconds"] + 2


def test_interrupt_after_receipt_preserves_uncertain_attempt(
    workspace, dataset_factory, monkeypatch
):
    dataset_factory()
    destination, _ = prepare(workspace, "omnidocbench", "receipt-write", workspace.data, 1, 42)
    settings = ToolboxSettings(("http://toolbox.test",), ("docling",), "ollama")
    monkeypatch.setattr(inference, "resolve_python", lambda *_: (Path(sys.executable), {}))
    monkeypatch.setattr(inference, "git", lambda *args: "commit" if "rev-parse" in args else "")
    monkeypatch.setattr(inference, "read_toolbox_settings", lambda *_: settings)
    monkeypatch.setattr(inference, "check_toolbox", lambda *_: {"ok": True, "identity": {}})
    launcher = processes._RECEIPT_LAUNCHER.replace(
        "        write_receipt()\n", "        write_receipt()\n        time.sleep(2)\n"
    )
    assert launcher != processes._RECEIPT_LAUNCHER
    monkeypatch.setattr(processes, "_RECEIPT_LAUNCHER", launcher)

    def launch(command, log, **kwargs):
        receipt = kwargs["launch_receipt"]

        def interrupt_after_receipt():
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if receipt.is_file():
                    os.kill(os.getpid(), signal.SIGINT)
                    return
                time.sleep(0.005)

        interrupter = threading.Thread(target=interrupt_after_receipt)
        interrupter.start()
        try:
            return run_logged([sys.executable, "-c", "pass"], log, **kwargs)
        finally:
            interrupter.join(timeout=6)

    monkeypatch.setattr(inference, "run_logged", launch)
    with pytest.raises(KeyboardInterrupt):
        inference.predict(
            workspace,
            "receipt-write",
            workspace.root,
            None,
            timeout=5,
            engine="structure",
            provider="docling",
        )
    row = read(destination / "inference.json")["cases"][0]
    assert row["status"] == "failed"
    assert row["attempts"] == row["failed_attempts"] == 1
    assert row["launch_state"] == "possibly_launched"
    assert row["uncertain_attempts"] == 1
    assert not (destination / "prediction-manifest.json").exists()
