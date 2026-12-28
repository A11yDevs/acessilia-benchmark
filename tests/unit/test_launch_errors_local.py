"""Regressões do lançamento rastreado e da contagem de tarefas em /proc."""

import errno
import io
import sys
from types import SimpleNamespace

import pytest

import acessilia_benchmark.processes as processes


def _supervision_check(entries, open_status):
    class ScannedEntries:
        def __iter__(self):
            return iter(entries)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    source = processes._RECEIPT_LAUNCHER.split("def can_supervise():", 1)[1].split(
        "\nif not can_supervise():", 1
    )[0]
    namespace = {
        "resource": SimpleNamespace(getrlimit=lambda _: (8, 8), RLIMIT_NPROC=1, RLIM_INFINITY=-1),
        "os": SimpleNamespace(scandir=lambda _: ScannedEntries(), getuid=lambda: 1000),
        "open": open_status,
    }
    exec("def can_supervise():" + source, namespace)
    return namespace["can_supervise"]()


def test_proc_entries_disappearing_during_scan_do_not_disable_supervision():
    def gone():
        raise FileNotFoundError(errno.ENOENT, "processo terminou")

    def vanished_status(path, **kwargs):
        if path == "/proc/2/status":
            gone()
        return io.StringIO("Name:\ttest\nThreads:\t2\n")

    entries = [
        SimpleNamespace(name="1", path="/proc/1", stat=gone),
        SimpleNamespace(name="2", path="/proc/2", stat=lambda: SimpleNamespace(st_uid=1000)),
        SimpleNamespace(name="3", path="/proc/3", stat=lambda: SimpleNamespace(st_uid=1000)),
    ]
    assert _supervision_check(entries, vanished_status)


def test_proc_permission_error_keeps_conservative_fallback():
    def denied():
        raise PermissionError(errno.EACCES, "acesso negado")

    entry = SimpleNamespace(name="1", path="/proc/1", stat=denied)
    assert not _supervision_check([entry], lambda *args, **kwargs: None)


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("failure", ["missing_interpreter", "invalid_format"])
def test_launch_error_preserves_os_cause_without_counting_attempt(
    tmp_path, monkeypatch, fallback, failure
):
    if fallback:
        launcher = processes._RECEIPT_LAUNCHER.replace("if not can_supervise():", "if True:")
        monkeypatch.setattr(processes, "_RECEIPT_LAUNCHER", launcher)
    executable = tmp_path / "comando-á"
    contents = "#!/caminho/inexistente\n" if failure == "missing_interpreter" else "invalid\n"
    executable.write_text(contents, encoding="utf-8")
    executable.chmod(0o755)
    receipt = tmp_path / "receipt"
    timing = processes.ProcessTiming()
    callbacks = []

    with pytest.raises(OSError) as caught:
        processes.run_logged(
            [str(executable)],
            tmp_path / "log",
            timeout=3,
            timing=timing,
            on_started=lambda: callbacks.append(True),
            launch_receipt=receipt,
            launch_token="0123456789abcdef0123456789abcdef",
        )

    expected_errno = errno.ENOENT if failure == "missing_interpreter" else errno.ENOEXEC
    assert caught.value.errno == expected_errno
    assert caught.value.filename == str(executable)
    assert not timing.launched and not timing.timed_out and timing.seconds is None
    assert not callbacks and not receipt.exists()


def test_deadline_before_launcher_starts_is_timeout_without_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(
        processes,
        "_RECEIPT_LAUNCHER",
        "import time; time.sleep(0.4)\n" + processes._RECEIPT_LAUNCHER,
    )
    timing = processes.ProcessTiming()
    receipt = tmp_path / "receipt"
    result = processes.run_logged(
        [sys.executable, "-c", "pass"],
        tmp_path / "log",
        timeout=0.08,
        timing=timing,
        launch_receipt=receipt,
        launch_token="0123456789abcdef0123456789abcdef",
    )
    assert result.timed_out and timing.timed_out
    assert not result.launched and not timing.launched and not receipt.exists()


def test_target_deadline_counts_confirmed_launch(tmp_path):
    timing = processes.ProcessTiming()
    result = processes.run_logged(
        [sys.executable, "-c", "import time; time.sleep(3)"],
        tmp_path / "log",
        timeout=0.5,
        timing=timing,
        on_started=lambda: None,
    )
    assert result.timed_out and timing.timed_out
    assert result.launched and timing.launched
    assert (tmp_path / "log").exists()
