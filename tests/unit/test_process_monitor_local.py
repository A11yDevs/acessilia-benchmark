"""Exercise deadline monitoring without remote services or extra task slots."""

import ctypes
import fcntl
import os
import signal
import struct
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from acessilia_benchmark import processes
from acessilia_benchmark.processes import ProcessTiming, _wait_for_receipt, run_logged


def test_slow_callback_cannot_extend_deadline(tmp_path):
    marker = tmp_path / "finished"
    command = [
        sys.executable,
        "-c",
        "import pathlib,sys,time; time.sleep(3); pathlib.Path(sys.argv[1]).touch()",
        str(marker),
    ]
    timing = ProcessTiming()
    result = run_logged(
        command, tmp_path / "log", timeout=0.15, timing=timing, on_started=lambda: time.sleep(0.4)
    )
    assert result.timed_out and timing.timed_out
    assert result.returncode == -signal.SIGKILL
    assert timing.seconds == result.seconds < 0.4
    assert not marker.exists()


def test_native_callback_cannot_delay_child_timeout(tmp_path):
    marker = tmp_path / "finished"
    command = [
        sys.executable,
        "-c",
        "import pathlib,sys,time; time.sleep(.09); pathlib.Path(sys.argv[1]).touch()",
        str(marker),
    ]
    timing = ProcessTiming()
    libc = ctypes.PyDLL(None)
    libc.sleep.argtypes = [ctypes.c_uint]
    result = run_logged(
        command,
        tmp_path / "native-log",
        timeout=0.08,
        timing=timing,
        on_started=lambda: libc.sleep(1),
    )
    assert result.timed_out and timing.timed_out
    assert result.returncode == -signal.SIGKILL
    assert result.seconds <= 0.08
    assert not marker.exists()


def test_early_exit_is_measured_during_slow_callback(tmp_path):
    result = run_logged(
        [sys.executable, "-c", "pass"],
        tmp_path / "log",
        timeout=2,
        on_started=lambda: time.sleep(0.5),
    )
    assert result.returncode == 0 and not result.timed_out
    assert result.seconds < 0.5


def test_interrupt_after_timeout_keeps_timing_and_restores_alarm(tmp_path):
    previous = signal.getsignal(signal.SIGALRM)
    timing = ProcessTiming()

    def interrupted_checkpoint():
        time.sleep(0.3)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_logged(
            [sys.executable, "-c", "import time; time.sleep(3)"],
            tmp_path / "log",
            timeout=0.1,
            timing=timing,
            on_started=interrupted_checkpoint,
        )
    assert timing.timed_out and timing.seconds is not None
    assert signal.getsignal(signal.SIGALRM) is previous
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_existing_alarm_is_preserved(tmp_path):
    previous = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    if any(old_timer):
        pytest.skip("An application timer is already active")

    seen = []

    def alarm_handler(signum, frame):
        seen.append(signum)

    try:
        signal.signal(signal.SIGALRM, alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, 10, 10)
        result = run_logged(
            [sys.executable, "-c", "pass"],
            tmp_path / "log",
            timeout=2,
            on_started=lambda: (os.kill(os.getpid(), signal.SIGALRM), time.sleep(0.05)),
        )
        delay, interval = signal.getitimer(signal.ITIMER_REAL)
        assert result.returncode == 0
        assert seen == [signal.SIGALRM]
        assert signal.getsignal(signal.SIGALRM) is alarm_handler
        assert 0 < delay <= 10 and interval == 10
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def test_custom_alarm_handler_keeps_child_runtime_out_of_callback_duration(tmp_path):
    previous = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    if any(old_timer):
        pytest.skip("An application timer is already active")

    def alarm_handler(signum, frame):
        return None

    try:
        signal.signal(signal.SIGALRM, alarm_handler)
        result = run_logged(
            [sys.executable, "-c", "pass"],
            tmp_path / "custom-alarm-duration.log",
            timeout=2,
            on_started=lambda: time.sleep(0.4),
        )
        assert result.returncode == 0 and not result.timed_out
        assert result.seconds < 0.2
        assert signal.getsignal(signal.SIGALRM) is alarm_handler
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def test_custom_alarm_handler_timeout_kills_descendant_group(tmp_path):
    previous = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    if any(old_timer):
        pytest.skip("An application timer is already active")
    marker = tmp_path / "late-descendant"
    descendant = "import pathlib,sys,time; time.sleep(.25); pathlib.Path(sys.argv[1]).touch()"
    parent = (
        "import subprocess,sys,time; "
        "subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]); "
        "time.sleep(3)"
    )

    def alarm_handler(signum, frame):
        return None

    try:
        signal.signal(signal.SIGALRM, alarm_handler)
        result = run_logged(
            [sys.executable, "-c", parent, descendant, str(marker)],
            tmp_path / "custom-alarm-group.log",
            timeout=0.12,
            on_started=lambda: time.sleep(0.4),
        )
        assert result.timed_out
        assert result.returncode == -signal.SIGKILL
        assert not marker.exists()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def test_launcher_timer_uses_remaining_parent_deadline(tmp_path):
    marker = tmp_path / "late-after-parent-deadline"
    command = [
        sys.executable,
        "-c",
        "import pathlib,sys,time; time.sleep(.195); pathlib.Path(sys.argv[1]).touch()",
        str(marker),
    ]
    timing = ProcessTiming()
    libc = ctypes.PyDLL(None)
    libc.usleep.argtypes = [ctypes.c_uint]
    result = run_logged(
        command,
        tmp_path / "absolute-deadline.log",
        timeout=0.2,
        timing=timing,
        on_started=lambda: libc.usleep(500_000),
    )
    assert result.timed_out and timing.timed_out
    assert result.returncode == -signal.SIGKILL
    assert result.seconds <= 0.2
    assert not marker.exists()


def test_exec_failure_does_not_confirm_or_count_launch(tmp_path):
    executable = tmp_path / "broken-shebang"
    executable.write_text("#!/path/that/does/not/exist\npass\n", encoding="utf-8")
    executable.chmod(0o755)
    receipt = tmp_path / "receipt"
    timing = ProcessTiming()
    callbacks = []

    with pytest.raises(FileNotFoundError):
        run_logged(
            [str(executable)],
            tmp_path / "broken-shebang.log",
            timeout=2,
            timing=timing,
            on_started=lambda: callbacks.append(True),
            launch_receipt=receipt,
            launch_token="0123456789abcdef0123456789abcdef",
        )
    assert not timing.launched and timing.seconds is None
    assert not callbacks
    assert not receipt.exists()


def test_relative_path_is_resolved_from_subprocess_cwd(tmp_path):
    cwd = tmp_path / "run"
    executable = cwd / "bin" / "local-command"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\nprintf 'cwd-ok\\n'\n", encoding="utf-8")
    executable.chmod(0o755)

    result = run_logged(
        ["local-command"],
        tmp_path / "relative-path.log",
        timeout=2,
        cwd=cwd,
        env={"PATH": "bin"},
        on_started=lambda: None,
    )
    assert result.returncode == 0
    assert (tmp_path / "relative-path.log").read_text(encoding="utf-8") == "cwd-ok\n"


def test_native_callback_kills_entire_group_at_deadline(tmp_path):
    marker = tmp_path / "late-native-descendant"
    descendant = "import pathlib,sys,time; time.sleep(.4); pathlib.Path(sys.argv[1]).touch()"
    parent = (
        "import subprocess,sys,time; "
        "subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]); time.sleep(3)"
    )
    libc = ctypes.PyDLL(None)
    libc.usleep.argtypes = [ctypes.c_uint]
    result = run_logged(
        [sys.executable, "-c", parent, descendant, str(marker)],
        tmp_path / "native-group.log",
        timeout=0.25,
        on_started=lambda: libc.usleep(600_000),
    )
    assert result.timed_out and result.returncode == -signal.SIGKILL
    assert not marker.exists()


def test_native_callback_does_not_misclassify_earlier_signal(tmp_path):
    libc = ctypes.PyDLL(None)
    libc.usleep.argtypes = [ctypes.c_uint]
    result = run_logged(
        [sys.executable, "-c", "import os,signal; os.kill(os.getpid(),signal.SIGKILL)"],
        tmp_path / "early-signal.log",
        timeout=0.4,
        on_started=lambda: libc.usleep(600_000),
    )
    assert result.returncode == -signal.SIGKILL
    assert not result.timed_out
    assert result.seconds < 0.4


def test_supervisor_crash_cleans_up_target_group(tmp_path):
    marker = tmp_path / "after-supervisor-crash"
    script = (
        "import os,pathlib,signal,sys,time; "
        "os.kill(os.getppid(),signal.SIGKILL) if os.getppid()!=int(sys.argv[2]) else sys.exit(1); "
        "time.sleep(.4); pathlib.Path(sys.argv[1]).touch()"
    )
    result = run_logged(
        [sys.executable, "-c", script, str(marker), str(os.getpid())],
        tmp_path / "supervisor-crash.log",
        timeout=2,
        on_started=lambda: None,
    )
    time.sleep(0.5)
    assert result.returncode != 0
    assert not marker.exists()


def test_pass_fds_reaches_child(tmp_path):
    read_fd, write_fd = os.pipe()
    receipt = tmp_path / "receipt"
    token = "0123456789abcdef0123456789abcdef"
    timing = ProcessTiming()
    try:
        result = run_logged(
            [
                sys.executable,
                "-c",
                "import os,sys; os.write(int(sys.argv[1]), b'ok')",
                str(write_fd),
            ],
            tmp_path / "log",
            timeout=2,
            pass_fds=(write_fd,),
            timing=timing,
            on_started=lambda: None,
            launch_receipt=receipt,
            launch_token=token,
        )
        assert result.returncode == 0 and result.launched
        assert timing.launched and receipt.read_text() == token
        assert os.read(read_fd, 2) == b"ok"
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_receipt_ack_supports_descriptors_above_select_fd_setsize(tmp_path):
    read_fd, write_fd = os.pipe()
    try:
        try:
            high_read_fd = fcntl.fcntl(read_fd, fcntl.F_DUPFD, 2048)
        except OSError as error:
            pytest.skip(f"Descritor alto indisponível: {error}")
        receipt = tmp_path / "receipt"
        token = "0123456789abcdef0123456789abcdef"
        receipt.write_text(token, encoding="ascii")
        os.write(write_fd, b"\x01")
        assert _wait_for_receipt(receipt, token, time.perf_counter() + 1, high_read_fd)
    finally:
        os.close(read_fd)
        os.close(write_fd)
        if "high_read_fd" in locals():
            os.close(high_read_fd)


def test_receipt_is_durable_before_target_can_execute(tmp_path, monkeypatch):
    source = processes._RECEIPT_LAUNCHER.replace(
        "    try:\n        write_receipt()\n",
        "    try:\n        time.sleep(.2)\n        write_receipt()\n",
    )
    assert source != processes._RECEIPT_LAUNCHER
    monkeypatch.setattr(processes, "_RECEIPT_LAUNCHER", source)
    receipt = tmp_path / "receipt"
    token = "0123456789abcdef0123456789abcdef"
    marker = tmp_path / "observed"
    code = (
        "import pathlib,sys; receipt,marker=map(pathlib.Path,sys.argv[1:3]); "
        "assert receipt.read_text()==sys.argv[3]; marker.touch()"
    )
    result = run_logged(
        [sys.executable, "-c", code, str(receipt), str(marker), token],
        tmp_path / "log",
        timeout=3,
        on_started=lambda: None,
        launch_receipt=receipt,
        launch_token=token,
    )
    assert result.returncode == 0 and result.launched and marker.exists()


def test_crash_after_receipt_before_exec_leaves_uncertain_attempt(tmp_path, monkeypatch):
    source = processes._RECEIPT_LAUNCHER.replace(
        "prepare_receipt()\ngate_read, gate_write = os.pipe()",
        "prepare_receipt()\nos.kill(os.getpid(), signal.SIGKILL)\n"
        "gate_read, gate_write = os.pipe()",
    )
    assert source != processes._RECEIPT_LAUNCHER
    monkeypatch.setattr(processes, "_RECEIPT_LAUNCHER", source)
    receipt = tmp_path / "receipt"
    token = "0123456789abcdef0123456789abcdef"
    marker = tmp_path / "executed"
    callbacks = []
    result = run_logged(
        [
            sys.executable,
            "-c",
            "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()",
            str(marker),
        ],
        tmp_path / "log",
        timeout=3,
        on_started=lambda: callbacks.append(True),
        launch_receipt=receipt,
        launch_token=token,
    )
    assert result.returncode != 0 and not result.launched
    assert receipt.read_text() == token and not marker.exists() and not callbacks


def test_deadline_during_receipt_does_not_execute_target(tmp_path, monkeypatch):
    source = processes._RECEIPT_LAUNCHER.replace(
        "    try:\n        write_receipt()\n",
        "    try:\n        time.sleep(.3)\n        write_receipt()\n",
    )
    monkeypatch.setattr(processes, "_RECEIPT_LAUNCHER", source)
    receipt = tmp_path / "receipt"
    marker = tmp_path / "executed"
    timing = ProcessTiming()
    result = run_logged(
        [
            sys.executable,
            "-c",
            "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()",
            str(marker),
        ],
        tmp_path / "log",
        timeout=0.1,
        timing=timing,
        on_started=lambda: pytest.fail("Execução não confirmada."),
        launch_receipt=receipt,
        launch_token="0123456789abcdef0123456789abcdef",
    )
    assert result.timed_out and timing.timed_out and not result.launched
    assert not receipt.exists() and not marker.exists()


def test_timeout_frame_before_exec_ack_is_consumed():
    read_fd, write_fd = os.pipe()
    timing = ProcessTiming()
    try:
        os.write(write_fd, b"\x06" + struct.pack("!di", time.perf_counter(), -signal.SIGKILL))
        assert not _wait_for_receipt(None, None, time.perf_counter() + 1, read_fd, timing)
        assert timing.timed_out and not timing.launched
        os.set_blocking(read_fd, False)
        with pytest.raises(BlockingIOError):
            os.read(read_fd, 1)
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_timeout_reaps_target_and_descendants(tmp_path):
    pid_file = tmp_path / "pids"
    child = (
        "import os,pathlib,sys,time; "
        "pathlib.Path(sys.argv[1]).open('a').write(str(os.getpid())+'\\n'); time.sleep(5)"
    )
    parent = (
        "import os,pathlib,subprocess,sys,time; "
        "pathlib.Path(sys.argv[1]).open('a').write(str(os.getpid())+'\\n'); "
        "subprocess.Popen([sys.executable,'-c',sys.argv[2],sys.argv[1]]); time.sleep(5)"
    )
    result = run_logged(
        [sys.executable, "-c", parent, str(pid_file), child],
        tmp_path / "log",
        timeout=0.8,
        on_started=lambda: None,
    )
    assert result.timed_out
    pids = [int(pid) for pid in pid_file.read_text().splitlines()]
    assert len(pids) == 2
    assert all(not Path(f"/proc/{pid}").exists() for pid in pids)


def test_cleanup_after_target_exit_does_not_count_as_timeout(tmp_path, monkeypatch):
    source = processes._RECEIPT_LAUNCHER.replace(
        "reap_deadline = time.perf_counter() + .25",
        "time.sleep(2.2)\nreap_deadline = time.perf_counter() + .25",
    )
    assert source != processes._RECEIPT_LAUNCHER
    monkeypatch.setattr(processes, "_RECEIPT_LAUNCHER", source)
    timing = ProcessTiming()
    result = run_logged(
        [sys.executable, "-c", "pass"],
        tmp_path / "log",
        timeout=0.25,
        timing=timing,
        on_started=lambda: None,
    )
    assert result.returncode == 0 and not result.timed_out
    assert timing.seconds == result.seconds < 0.25


def test_supervisor_cleanup_has_its_own_bounded_deadline(tmp_path, monkeypatch):
    source = processes._RECEIPT_LAUNCHER.replace(
        "reap_deadline = time.perf_counter() + .25",
        "time.sleep(.7)\nreap_deadline = time.perf_counter() + .25",
    )
    monkeypatch.setattr(processes, "_RECEIPT_LAUNCHER", source)
    monkeypatch.setattr(processes, "_SUPERVISOR_CLEANUP_TIMEOUT", 0.1)
    with pytest.raises(RuntimeError, match="prazo de limpeza"):
        run_logged(
            [sys.executable, "-c", "pass"],
            tmp_path / "log",
            timeout=10,
            on_started=lambda: None,
        )


@pytest.mark.parametrize("supervisor_code", [0, -signal.SIGKILL])
def test_no_signal_to_old_group_after_supervisor_exit(monkeypatch, supervisor_code):
    class ExitedSupervisor:
        pid = 12345
        returncode = supervisor_code

    def unexpected_signal(*args):
        pytest.fail("PGID de supervisor encerrado não pode ser sinalizado.")

    monkeypatch.setattr(os, "killpg", unexpected_signal)
    processes._kill_and_wait(ExitedSupervisor(), processes._LaunchState(target_pid=54321))


def test_interruption_after_supervisor_exit_does_not_signal_old_group(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(os, "killpg", lambda *args: calls.append(args))

    def interrupt_after_exit():
        time.sleep(0.3)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_logged(
            [sys.executable, "-c", "pass"],
            tmp_path / "log",
            timeout=2,
            on_started=interrupt_after_exit,
        )
    assert not calls


@pytest.mark.parametrize("direct", [False, True])
def test_child_signals_are_restored_before_exec(tmp_path, monkeypatch, direct):
    if direct:
        monkeypatch.setattr(
            processes,
            "_RECEIPT_LAUNCHER",
            processes._RECEIPT_LAUNCHER.replace("if not can_supervise():", "if True:"),
        )
    result = run_logged(
        ["/bin/sh", "-c", "kill -PIPE $$; exit 42"],
        tmp_path / "log",
        timeout=3,
        on_started=lambda: None,
    )
    assert result.returncode == -signal.SIGPIPE


def test_direct_fallback_cleans_group_after_leader_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(
        processes,
        "_RECEIPT_LAUNCHER",
        processes._RECEIPT_LAUNCHER.replace("if not can_supervise():", "if True:"),
    )
    marker = tmp_path / "late"
    child = "import pathlib,sys,time; time.sleep(.4); pathlib.Path(sys.argv[1]).touch()"
    parent = (
        "import subprocess,sys; subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]])"
    )
    result = run_logged(
        [sys.executable, "-c", parent, child, str(marker)],
        tmp_path / "log",
        timeout=3,
        on_started=lambda: None,
    )
    assert result.returncode == 0
    time.sleep(0.5)
    assert not marker.exists()


def test_missing_supervisor_completion_is_not_success(tmp_path, monkeypatch):
    source = processes._RECEIPT_LAUNCHER.replace(
        "finished, returncode, timed_out = finish_target(child_pid)",
        "os._exit(0)\nfinished, returncode, timed_out = finish_target(child_pid)",
    )
    monkeypatch.setattr(processes, "_RECEIPT_LAUNCHER", source)
    with pytest.raises(RuntimeError, match="sem confirmar"):
        run_logged(
            [sys.executable, "-c", "pass"],
            tmp_path / "log",
            timeout=3,
            on_started=lambda: None,
        )


def test_supervisor_crash_after_completion_is_not_success(tmp_path, monkeypatch):
    source = processes._RECEIPT_LAUNCHER.replace(
        "# Orphaned descendants become our children and are reaped here.",
        "os.kill(os.getpid(), signal.SIGKILL)\n# Orphaned descendants become our children and are reaped here.",
    )
    assert source != processes._RECEIPT_LAUNCHER
    monkeypatch.setattr(processes, "_RECEIPT_LAUNCHER", source)
    with pytest.raises(RuntimeError, match="anormal"):
        run_logged(
            [sys.executable, "-c", "pass"],
            tmp_path / "log",
            timeout=3,
            on_started=lambda: None,
        )


def test_direct_target_dies_when_caller_is_killed(tmp_path):
    marker = tmp_path / "late"
    script = textwrap.dedent("""\
        import sys
        from pathlib import Path
        from acessilia_benchmark import processes
        processes._RECEIPT_LAUNCHER = processes._RECEIPT_LAUNCHER.replace(
            "if not can_supervise():", "if True:"
        )
        target = ("import os,pathlib,signal,sys,time; "
                  "signal.signal(signal.SIGALRM,signal.SIG_IGN); "
                  "os.kill(os.getppid(),signal.SIGKILL); time.sleep(.4); "
                  "pathlib.Path(sys.argv[1]).touch()")
        processes.run_logged([sys.executable, '-c', target, sys.argv[1]],
                             Path(sys.argv[1] + '.log'), timeout=3, on_started=lambda: None)
    """)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    caller = subprocess.Popen([sys.executable, "-c", script, str(marker)], env=env)
    try:
        assert caller.wait(timeout=5) == -signal.SIGKILL
        time.sleep(0.5)
        assert not marker.exists()
    finally:
        if caller.poll() is None:
            caller.kill()
            caller.wait()


def test_direct_fallback_enforces_deadline_before_blocking_callback(tmp_path, monkeypatch):
    source = processes._RECEIPT_LAUNCHER.replace("if not can_supervise():", "if True:")
    monkeypatch.setattr(processes, "_RECEIPT_LAUNCHER", source)
    marker = tmp_path / "late"
    child = "import pathlib,sys,time; time.sleep(.45); pathlib.Path(sys.argv[1]).touch()"
    parent = (
        "import signal,subprocess,sys,time; signal.signal(signal.SIGALRM,signal.SIG_IGN); "
        "subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]); time.sleep(5)"
    )
    libc = ctypes.PyDLL(None)
    libc.usleep.argtypes = [ctypes.c_uint]
    result = run_logged(
        [sys.executable, "-c", parent, child, str(marker)],
        tmp_path / "log",
        timeout=0.2,
        on_started=lambda: libc.usleep(600_000),
    )
    assert result.timed_out and result.returncode == -signal.SIGKILL
    assert not marker.exists()


def test_rlimit_nproc_leaves_child_its_thread_slot(tmp_path):
    # Limit only an isolated interpreter. Find the current UID's usable task
    # budget because other processes may already count against RLIMIT_NPROC.
    program = textwrap.dedent("""\
        import errno, resource, subprocess, sys
        from pathlib import Path
        from acessilia_benchmark.processes import run_logged

        hard = resource.getrlimit(resource.RLIMIT_NPROC)[1]
        upper = 65536 if hard == resource.RLIM_INFINITY else min(hard, 65536)
        def can_fork(limit):
            resource.setrlimit(resource.RLIMIT_NPROC, (limit, hard))
            try:
                subprocess.run(['/bin/true'], check=True)
                return True
            except OSError as error:
                if error.errno != errno.EAGAIN:
                    raise
                return False

        if upper < 2 or not can_fork(upper) or can_fork(1):
            print('SKIP: RLIMIT_NPROC is unavailable or bypassed')
            sys.exit(0)
        low, high = 1, upper
        while high - low > 1:
            middle = (low + high) // 2
            if can_fork(middle):
                high = middle
            else:
                low = middle
        resource.setrlimit(resource.RLIMIT_NPROC, (high + 1, hard))
        root = Path(sys.argv[1])
        script = ('import pathlib,sys,threading,time; time.sleep(.1); '
                  't=threading.Thread(target=lambda:None); t.start(); t.join(); '
                  'pathlib.Path(sys.argv[1]).touch()')
        result = run_logged([sys.executable, '-c', script, str(root / 'marker')],
                            root / 'log', timeout=5, on_started=lambda: None)
        assert result.returncode == 0, (result, (root / 'log').read_text())
        assert (root / 'marker').exists()
    """)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)],
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
    )
    if completed.stdout.startswith("SKIP:"):
        pytest.skip(completed.stdout.strip())
    assert completed.returncode == 0, completed.stdout + completed.stderr
