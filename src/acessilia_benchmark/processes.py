"""Bounded subprocess execution with cleanup of owned process groups."""

import json
import os
import selectors
import signal
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

_SUPERVISOR_CLEANUP_TIMEOUT = 5.0


@dataclass(frozen=True)
class ProcessResult:
    returncode: int
    seconds: float
    timed_out: bool = False
    launched: bool = True


@dataclass
class ProcessTiming:
    """Shared with the caller so an interrupted return cannot lose an attempt."""

    seconds: float | None = None
    timed_out: bool = False
    launched: bool = False


@dataclass
class _LaunchState:
    """The target's process group, announced before the target can execute."""

    target_pid: int | None = None
    direct: bool = False
    completion: tuple[float, int, bool] | None = None


def git(repo: Path, *arguments: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *arguments], text=True).strip()


def validate_timeout(timeout: float) -> None:
    if not 0 < timeout < float("inf"):
        raise ValueError("Timeout deve ser positivo e finito.")


@contextmanager
def _defer_launch_sigint():
    """Deliver Ctrl+C once Popen has either failed or handed us the child."""
    previous = signal.getsignal(signal.SIGINT)
    if threading.current_thread() is not threading.main_thread() or not callable(previous):
        yield
        return

    # A signal mask would be inherited by the child. Only defer the parent's
    # Python handler, and restore it before waiting or propagating an error.
    pending = None

    def defer(signum, frame):
        nonlocal pending
        pending = (signum, frame)

    try:
        signal.signal(signal.SIGINT, defer)
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if pending is not None:
            previous(*pending)


def run_logged(
    command: list[str],
    log: Path,
    *,
    timeout: float,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timing: ProcessTiming | None = None,
    on_started: Callable[[], None] | None = None,
    pass_fds: tuple[int, ...] = (),
    launch_receipt: Path | None = None,
    launch_token: str | None = None,
) -> ProcessResult:
    validate_timeout(timeout)
    log.parent.mkdir(parents=True, exist_ok=True)
    if timing is None:
        timing = ProcessTiming()
    timing.seconds = None
    timing.timed_out = False
    timing.launched = False
    started = time.perf_counter()
    process = None
    ack_read = None
    ack_write = None
    tracked_launch = launch_receipt is not None or launch_token is not None
    if tracked_launch and (launch_receipt is None or not launch_token):
        raise ValueError("Recibo e token são obrigatórios para lançamento rastreado.")
    receipt_path = Path(launch_receipt).resolve() if launch_receipt is not None else None
    if tracked_launch or on_started is not None:
        if not command:
            raise ValueError("Comando vazio.")
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
    wrapped_launch = tracked_launch or on_started is not None
    if wrapped_launch:
        _check_proc_pid_namespace()
        _check_proc_visibility()
        _check_pidfd_support()
    launch_state = _LaunchState() if wrapped_launch else None
    deadline = started + timeout if wrapped_launch else None
    try:
        with log.open("w", encoding="utf-8") as stream:
            launch_command = command
            launch_fds = tuple(pass_fds)
            if wrapped_launch:
                ack_read, ack_write = os.pipe()
                launch_command = [
                    sys.executable,
                    "-c",
                    _RECEIPT_LAUNCHER,
                    str(deadline),
                    str(receipt_path) if receipt_path is not None else "",
                    launch_token if launch_token is not None else "-",
                    str(ack_write) if ack_write is not None else "-1",
                    json.dumps(command),
                    json.dumps(pass_fds),
                    str(os.getpid()),
                ]
                if ack_write is not None:
                    launch_fds = tuple(dict.fromkeys((*pass_fds, ack_write)))
            with _defer_launch_sigint():
                process = subprocess.Popen(
                    launch_command,
                    cwd=cwd,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    **({"pass_fds": launch_fds} if launch_fds else {}),
                )
            if ack_write is not None:
                os.close(ack_write)
                ack_write = None
            if deadline is None:
                deadline = time.perf_counter() + timeout
            confirmed_launch = (
                _wait_for_receipt(
                    receipt_path if tracked_launch else None,
                    launch_token if tracked_launch else None,
                    deadline,
                    ack_read,
                    timing,
                    launch_state,
                )
                if wrapped_launch
                else True
            )
            timing.launched = timing.launched or confirmed_launch
            if not confirmed_launch or on_started is None:
                result = _wait_for_result(
                    process,
                    started,
                    deadline,
                    timing,
                    completion_fd=ack_read,
                    launch_state=launch_state,
                )
            elif launch_state is not None and launch_state.direct:
                # No task slot is available for a supervisor. Keep the caller
                # in control of the deadline until the process group is gone.
                # The durable receipt already covers a crash before callback.
                result = _wait_for_result(
                    process,
                    started,
                    deadline,
                    timing,
                    cap_seconds=timeout,
                    completion_fd=ack_read,
                    launch_state=launch_state,
                )
                on_started()
            else:
                # The launcher supervises the group during checkpointing.
                on_started()
                result = _wait_for_result(
                    process,
                    started,
                    deadline,
                    timing,
                    cap_seconds=timeout,
                    completion_fd=ack_read,
                    launch_state=launch_state,
                )
            result = ProcessResult(
                result.returncode, result.seconds, result.timed_out, timing.launched
            )
        return result
    except BaseException:
        try:
            if process is None:
                raise
            _kill_and_wait(process, launch_state)
        except KeyboardInterrupt:
            # A timeout can be interrupted before either killpg or wait completes.
            if process is not None:
                _kill_and_wait(process, launch_state)
            raise
        raise
    finally:
        if timing.seconds is None and timing.launched:
            completion = _read_completion(ack_read, started, deadline or started + timeout)
            if completion is not None:
                timing.seconds = completion[0]
                timing.timed_out = (
                    timing.timed_out
                    or completion[2]
                    or (deadline is not None and completion[0] >= deadline - started)
                )
            elif process is not None:
                timing.seconds = min(time.perf_counter() - started, timeout)
        if ack_read is not None:
            os.close(ack_read)
        if ack_write is not None:
            os.close(ack_write)


def _wait_for_result(
    process: subprocess.Popen,
    started: float,
    deadline: float,
    timing: ProcessTiming,
    *,
    cap_seconds: float | None = None,
    completion_fd: int | None = None,
    launch_state: _LaunchState | None = None,
) -> ProcessResult:
    timed_out = timing.timed_out
    completion = None
    if launch_state is not None and launch_state.completion is not None:
        finished, returncode, supervisor_timeout = launch_state.completion
        completion = max(0.0, finished - started), returncode, supervisor_timeout
    if (
        completion is None
        and launch_state is not None
        and launch_state.target_pid is not None
        and completion_fd is not None
    ):
        # Observe the target's completion directly. Waiting for the
        # supervisor first would charge its cleanup to the target's timeout.
        with selectors.DefaultSelector() as selector:
            selector.register(completion_fd, selectors.EVENT_READ)
            if selector.select(max(0.0, deadline - time.perf_counter()) + 0.1):
                completion = _read_completion(completion_fd, started, deadline)
    if completion is not None:
        try:
            _wait_for_supervisor_exit(
                process, time.perf_counter() + _SUPERVISOR_CLEANUP_TIMEOUT, completed=True
            )
        except subprocess.TimeoutExpired:
            _kill_and_wait(process, launch_state)
            timing.seconds = completion[0]
            timing.timed_out = timing.timed_out or completion[2]
            raise RuntimeError("Supervisor excedeu o prazo de limpeza.") from None
        code = completion[1]
    else:
        try:
            if launch_state is None or launch_state.direct:
                code = _wait_for_group_exit(process, deadline)
            else:
                code = _wait_for_supervisor_exit(process, deadline, completed=False)
        except subprocess.TimeoutExpired:
            timing.timed_out = True
            _kill_and_wait(process, launch_state)
            code = -signal.SIGKILL
            timed_out = True
    if completion is None:
        completion = _read_completion(completion_fd, started, deadline)
    if (
        completion is None
        and launch_state is not None
        and launch_state.target_pid is not None
        and not timing.timed_out
        and code == 0
    ):
        raise RuntimeError("Supervisor terminou sem confirmar a conclusão do comando.")
    if (
        completion is not None
        and launch_state is not None
        and launch_state.target_pid is not None
        and process.returncode != 0
    ):
        timing.seconds = completion[0]
        timing.timed_out = timing.timed_out or completion[2]
        raise RuntimeError("Supervisor encerrou de forma anormal durante a limpeza.")
    if completion is not None:
        seconds, child_returncode, supervisor_timeout = completion
        code = child_returncode
        timing.timed_out = timing.timed_out or supervisor_timeout
        if code < 0:
            _kill_and_wait(process, launch_state)
        if seconds >= deadline - started:
            timing.timed_out = True
            _kill_and_wait(process, launch_state)
            code = -signal.SIGKILL
            timed_out = True
    else:
        seconds = time.perf_counter() - started
        if code < 0:
            _kill_and_wait(process, launch_state)
    if (
        completion is None
        and not timed_out
        and code in (-signal.SIGALRM, -signal.SIGKILL)
        and time.perf_counter() >= deadline
    ):
        timing.timed_out = True
        _kill_and_wait(process, launch_state)
        code = -signal.SIGKILL
        timed_out = True
    if timing.timed_out:
        _kill_and_wait(process, launch_state)
        code = -signal.SIGKILL
        timed_out = True
    if cap_seconds is not None:
        seconds = min(seconds, cap_seconds)
    timing.seconds = seconds
    return ProcessResult(code, seconds, timed_out)


def _wait_for_receipt(
    receipt: Path | None,
    token: str | None,
    deadline: float,
    ack_fd: int | None,
    timing: ProcessTiming | None = None,
    launch_state: _LaunchState | None = None,
) -> bool:
    if ack_fd is None:
        return False
    direct_ready = False
    with selectors.DefaultSelector() as selector:
        selector.register(ack_fd, selectors.EVENT_READ)
        while True:
            remaining = max(0.0, deadline - time.perf_counter())
            if not selector.select(remaining):
                if timing is not None:
                    timing.timed_out = True
                return False
            with _defer_launch_sigint():
                response = os.read(ack_fd, 1)
                if response == b"\x05":
                    target_pid = struct.unpack("!I", _read_exact(ack_fd, 4))[0]
                    if launch_state is not None:
                        launch_state.target_pid = target_pid
                elif response == b"\x03":
                    direct_ready = True
                    if launch_state is not None:
                        launch_state.direct = True
                elif response in (b"\x02", b"\x06"):
                    finished, returncode = struct.unpack("!di", _read_exact(ack_fd, 12))
                    if launch_state is not None:
                        launch_state.completion = finished, returncode, response == b"\x06"
                    if response == b"\x06" and timing is not None:
                        timing.timed_out = True
            if response not in (b"\x03", b"\x05"):
                break
    if response == b"\x04":
        _raise_launch_error(ack_fd)
    if response == b"\x00":
        if timing is not None:
            timing.timed_out = True
        return False
    if response not in (b"", b"\x01") or (response == b"" and not direct_ready):
        return False
    if receipt is not None:
        if not receipt.is_file():
            return False
        if token is None or receipt.read_text(encoding="ascii") != token:
            raise ValueError("Receipt/ACK de lançamento incompatível com o token.")
    if timing is not None:
        with _defer_launch_sigint():
            timing.launched = True
    return True


def _read_exact(fd: int, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        block = os.read(fd, size - len(data))
        if not block:
            raise RuntimeError("Resposta de lançamento incompleta.")
        data.extend(block)
    return bytes(data)


def _raise_launch_error(fd: int) -> None:
    size = struct.unpack("!I", _read_exact(fd, 4))[0]
    if size > 1_048_576:
        raise RuntimeError("Resposta de erro de lançamento inválida.")
    error = json.loads(_read_exact(fd, size))
    raise OSError(error["errno"], error["strerror"], error["filename"], None, error["filename2"])


def _read_completion(
    completion_fd: int | None, started: float, deadline: float
) -> tuple[float, int, bool] | None:
    if completion_fd is None:
        return None
    frame = bytearray()
    while len(frame) < 13:
        block = os.read(completion_fd, 13 - len(frame))
        if not block:
            break
        frame.extend(block)
    if len(frame) != 13 or frame[0] not in (2, 6):
        return None
    finished, returncode = struct.unpack("!di", frame[1:])
    seconds = max(0.0, finished - started)
    return seconds, returncode, frame[0] == 6


_RECEIPT_LAUNCHER = r"""
import ctypes, errno, json, os, pathlib, resource, signal, struct, sys, tempfile, time
deadline = float(sys.argv[1])
receipt = pathlib.Path(sys.argv[2]) if sys.argv[2] else None
token = sys.argv[3]
status_fd = int(sys.argv[4])
command = json.loads(sys.argv[5])
target_fds = tuple(json.loads(sys.argv[6]))
caller_pid = int(sys.argv[7])
target_pid = None
stop_requested = False
deadline_reached = False

def send_status(value):
    try:
        while value:
            value = value[os.write(status_fd, value):]
    except BrokenPipeError:
        pass

def error_payload(error):
    return json.dumps({
        'errno': error.errno,
        'strerror': error.strerror,
        'filename': os.fsdecode(error.filename) if error.filename is not None else None,
        'filename2': os.fsdecode(error.filename2) if error.filename2 is not None else None,
    }).encode('ascii')

def send_launch_error(error):
    payload = error_payload(error)
    send_status(b'\x04' + struct.pack('!I', len(payload)) + payload)

def sync_directory(path):
    directory_fd = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)

def remove_receipt():
    if receipt is not None:
        try:
            receipt.unlink()
        except FileNotFoundError:
            return
        sync_directory(receipt.parent)

def write_receipt():
    # A durable receipt precedes *any* target execution. A crash after this
    # point may count a launch that did not actually reach exec.
    if receipt is None:
        return
    fd, temporary = tempfile.mkstemp(dir=receipt.parent, prefix='.launch-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(token.encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, receipt)
        sync_directory(receipt.parent)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass

def stop_group(signum, frame):
    global stop_requested, deadline_reached
    stop_requested = True
    deadline_reached = deadline_reached or signum == signal.SIGALRM
    if target_pid is not None:
        try:
            os.killpg(target_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM, signal.SIGTERM})
signal.signal(signal.SIGALRM, stop_group)
signal.signal(signal.SIGTERM, stop_group)
remaining = deadline - time.perf_counter()
if remaining <= 0:
    send_status(b'\x00')
    os._exit(124)
signal.setitimer(signal.ITIMER_REAL, remaining)

# Linux lets the supervisor reap orphaned descendants and lets a target die
# with its supervisor even if the latter is externally killed.
libc = ctypes.CDLL(None, use_errno=True)
def prctl(option, value):
    if libc.prctl(option, value, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))

def restore_child_signals():
    for name in ('SIGPIPE', 'SIGXFZ', 'SIGXFSZ'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_DFL)

def can_supervise():
    # Keep a task slot available for the command when RLIMIT_NPROC is tight.
    limit = resource.getrlimit(resource.RLIMIT_NPROC)[0]
    if limit == resource.RLIM_INFINITY or limit >= 65536:
        return True
    try:
        count = 0
        uid = os.getuid()
        with os.scandir('/proc') as entries:
            for entry in entries:
                if not entry.name.isdigit():
                    continue
                try:
                    if entry.stat().st_uid != uid:
                        continue
                    with open(entry.path + '/status', encoding='ascii') as stream:
                        for line in stream:
                            if line.startswith('Threads:'):
                                count += int(line.split()[1])
                                break
                except (FileNotFoundError, ProcessLookupError):
                    continue
        return limit - count >= 2
    except (OSError, ValueError):
        return False

def probe_task_slots():
    # RLIMIT_NPROC may count tasks invisible in this procfs namespace.
    # Ask the kernel whether two additional tasks can coexist, leaving
    # one slot for the command after the supervisor starts it.
    try:
        read_fd, write_fd = os.pipe()
    except OSError:
        return False
    first = second = None
    try:
        first = os.fork()
        if first == 0:
            try:
                os.close(write_fd)
                os.read(read_fd, 1)
            finally:
                os._exit(0)
        second = os.fork()
        if second == 0:
            os._exit(0)
        return True
    except OSError:
        return False
    finally:
        os.close(read_fd)
        os.close(write_fd)
        if second:
            os.waitpid(second, 0)
        if first:
            os.waitpid(first, 0)

def prepare_receipt():
    try:
        write_receipt()
    except OSError as error:
        remove_receipt()
        send_launch_error(error)
        os._exit(125)
    if stop_requested or time.perf_counter() >= deadline:
        remove_receipt()
        send_status(b'\x00')
        os._exit(124)

def exec_direct():
    # With no spare task slot, exec in the session leader. The close-on-exec
    # status descriptor distinguishes successful exec from an exec error.
    try:
        prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except OSError as error:
        send_launch_error(error)
        os._exit(125)
    if os.getppid() != caller_pid:
        os._exit(125)
    prepare_receipt()
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        remove_receipt()
        send_status(b'\x00')
        os._exit(124)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    restore_child_signals()
    signal.setitimer(signal.ITIMER_REAL, remaining)
    os.set_inheritable(status_fd, False)
    send_status(b'\x03')
    try:
        os.execvpe(command[0], command, os.environ)
    except OSError as error:
        remove_receipt()
        send_launch_error(error)
        os._exit(127)

if not can_supervise():
    exec_direct()
if not probe_task_slots():
    exec_direct()

try:
    prctl(36, 1)  # PR_SET_CHILD_SUBREAPER
except OSError as error:
    send_launch_error(error)
    os._exit(125)
prepare_receipt()
gate_read, gate_write = os.pipe()
error_read, error_write = os.pipe()
supervisor_pid = os.getpid()
blocked = {signal.SIGALRM, signal.SIGTERM}
previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, blocked)
try:
    child_pid = os.fork()
except OSError as error:
    signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
    os.close(gate_read)
    os.close(gate_write)
    os.close(error_read)
    os.close(error_write)
    if error.errno == errno.EAGAIN:
        # Receipt is already durable. exec_direct writes it again harmlessly.
        exec_direct()
    remove_receipt()
    send_launch_error(error)
    os._exit(125)

if child_pid == 0:
    os.close(gate_write)
    os.close(error_read)
    os.close(status_fd)
    try:
        os.setpgid(0, 0)
        prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
        if os.getppid() != supervisor_pid:
            os._exit(125)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        restore_child_signals()
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        if os.read(gate_read, 1) != b'1':
            os._exit(125)
        os.close(gate_read)
        for fd in target_fds:
            os.set_inheritable(fd, True)
        os.execvpe(command[0], command, os.environ)
    except BaseException as error:
        if not isinstance(error, OSError):
            error = OSError(errno.EINVAL, str(error), command[0])
        payload = error_payload(error)
        try:
            while payload:
                payload = payload[os.write(error_write, payload):]
        finally:
            os._exit(127)

os.close(gate_read)
os.close(error_write)
target_pid = child_pid
try:
    # The gate prevents exec until the caller knows which group to clean up
    # if the supervisor is killed unexpectedly.
    os.setpgid(child_pid, child_pid)
    send_status(b'\x05' + struct.pack('!I', child_pid))
except ProcessLookupError:
    pass
finally:
    signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)

if time.perf_counter() >= deadline and not stop_requested:
    stop_group(signal.SIGALRM, None)
if not stop_requested:
    try:
        os.write(gate_write, b'1')
    except BrokenPipeError:
        pass
os.close(gate_write)
with os.fdopen(error_read, 'rb') as stream:
    launch_error = stream.read()

def finish_target(pid):
    global target_pid
    # Keep the leader as a zombie until its group has been signalled. This
    # reserves its PID and prevents signalling a recycled process group.
    os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
    finished = time.perf_counter()
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, blocked)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0)
        timed_out = deadline_reached
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        # A pending signal must never use the PID after waitpid releases it.
        target_pid = None
        _, status = os.waitpid(pid, 0)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
    return finished, os.waitstatus_to_exitcode(status), timed_out

if launch_error:
    finish_target(child_pid)
    remove_receipt()
    send_status(b'\x04' + struct.pack('!I', len(launch_error)) + launch_error)
    os._exit(127)
if not stop_requested:
    send_status(b'\x01')
finished, returncode, timed_out = finish_target(child_pid)
# Report completion after signalling the owned group but before potentially
# slow reaping of adopted descendants.
send_status((b'\x06' if timed_out else b'\x02')
            + struct.pack('!di', finished, returncode))
# Orphaned descendants become our children and are reaped here.
reap_deadline = time.perf_counter() + .25
while True:
    try:
        reaped, _ = os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        break
    if reaped == 0:
        if time.perf_counter() >= reap_deadline:
            break
        time.sleep(.001)
os._exit(0)
"""


def _wait_for_exit_unreaped(process: subprocess.Popen, deadline: float):
    """Observe our child without releasing its PID for reuse."""
    while True:
        status = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        if status is not None:
            return status
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(process.args, 0)
        time.sleep(min(remaining, 0.005))


def _process_session(pid: int) -> int | None:
    """Read the session ID of a live process, tolerating procfs races."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_bytes()
        fields = stat.rsplit(b") ", 1)[1].split()
        # A thread-group leader can be a zombie while worker threads still
        # run. Field 20 (num_threads) includes the leader.
        if fields[0] in (b"Z", b"X") and int(fields[17]) <= 1:
            return None
        return int(fields[3])
    except (FileNotFoundError, ProcessLookupError):
        return None
    except (OSError, IndexError, ValueError) as error:
        raise RuntimeError("Não foi possível verificar a sessão de um processo.") from error


def _check_proc_pid_namespace() -> None:
    """Require procfs PIDs to be interpreted in our current PID namespace."""
    try:
        status = Path("/proc/self/status").read_bytes()
    except OSError as error:
        raise RuntimeError("Não foi possível verificar o namespace de /proc.") from error
    namespace_ids = [line.split()[1:] for line in status.splitlines() if line.startswith(b"NSpid:")]
    # NSpid lists IDs from the procfs mount's namespace through the
    # process's own namespace. An ancestral mount has multiple entries,
    # even if the numeric IDs happen to be identical.
    if namespace_ids != [[str(os.getpid()).encode("ascii")]]:
        raise RuntimeError("O namespace de /proc é incompatível com o processo atual.")


def _check_proc_visibility() -> None:
    """Reject procfs mounts that can hide processes from session cleanup."""
    try:
        mountinfo = Path("/proc/self/mountinfo").read_bytes()
        proc_mounts = []
        for line in mountinfo.splitlines():
            mount, filesystem = line.split(b" - ", 1)
            fields, fs_fields = mount.split(), filesystem.split()
            if fields[4] != b"/proc":
                continue
            if fields[3] != b"/" or fs_fields[0] != b"proc":
                raise ValueError("/proc não é a raiz de procfs")
            proc_mounts.append(fields[5].split(b",") + fs_fields[2].split(b","))
        if not proc_mounts:
            raise ValueError("montagem de /proc ausente")
        for options in proc_mounts:
            if any(
                option.split(b"=", 1)[0] == b"hidepid"
                and option not in (b"hidepid=0", b"hidepid=off")
                for option in options
            ):
                raise ValueError("hidepid restringe a visibilidade")
    except (OSError, ValueError, IndexError) as error:
        raise RuntimeError("Não foi possível comprovar a visibilidade de /proc.") from error


def _check_pidfd_support() -> None:
    """Check that pidfd signaling is available before starting a command."""
    try:
        pid_fd = os.pidfd_open(os.getpid())
        try:
            signal.pidfd_send_signal(pid_fd, 0)
        finally:
            os.close(pid_fd)
    except (AttributeError, OSError) as error:
        raise RuntimeError("pidfd indisponível para a limpeza da sessão.") from error


def _kill_session_members(session_id: int) -> None:
    """Clean an isolated session while its leader's PID is still reserved."""
    _check_proc_pid_namespace()
    _check_proc_visibility()
    _check_pidfd_support()
    deadline = time.perf_counter() + 1.0
    empty_scans = 0
    failures: dict[int, Exception] = {}
    while True:
        found = False
        with os.scandir("/proc") as entries:
            for entry in entries:
                if time.perf_counter() >= deadline:
                    raise RuntimeError("A limpeza da sessão ficou incompleta no prazo disponível.")
                if not entry.name.isdigit():
                    continue
                pid = int(entry.name)
                if pid == session_id:
                    continue
                try:
                    if _process_session(pid) != session_id:
                        continue
                except (OSError, RuntimeError) as error:
                    failures[pid] = error
                    continue
                try:
                    pid_fd = os.pidfd_open(pid)
                except ProcessLookupError:
                    continue
                except (AttributeError, OSError) as error:
                    failures[pid] = error
                    continue
                try:
                    # A PID may have been reused between the first stat and
                    # pidfd_open. Verify membership again. If the PID was
                    # reused after opening, the pidfd still refers to the old
                    # process and cannot signal the replacement.
                    try:
                        if _process_session(pid) != session_id:
                            continue
                        signal.pidfd_send_signal(pid_fd, signal.SIGKILL)
                        found = True
                    except ProcessLookupError:
                        pass
                    except (AttributeError, OSError, RuntimeError) as error:
                        failures[pid] = error
                finally:
                    os.close(pid_fd)
        if found:
            empty_scans = 0
        else:
            # A process can fork while procfs is being enumerated.
            empty_scans += 1
            if empty_scans == 2:
                if failures:
                    raise RuntimeError(
                        f"A limpeza da sessão ficou incompleta para {len(failures)} processo(s)."
                    ) from next(iter(failures.values()))
                return
        if time.perf_counter() >= deadline:
            raise RuntimeError("A sessão do comando permaneceu ativa após o encerramento.")
        time.sleep(0.01)


def _wait_for_supervisor_exit(
    process: subprocess.Popen, deadline: float, *, completed: bool
) -> int:
    status = _wait_for_exit_unreaped(process, deadline)
    with _defer_launch_sigint():
        try:
            if not completed or status.si_code != os.CLD_EXITED or status.si_status != 0:
                # The unreaped session leader pins the session ID until cleanup
                # finishes. Never signal a numeric target PGID after a crash.
                _kill_session_members(process.pid)
        finally:
            code = process.wait()
    return code


def _wait_for_group_exit(process: subprocess.Popen, deadline: float) -> int:
    # Direct launches own the session leader. Signal its group while the
    # unreaped leader still reserves the numeric PID, even on a normal exit.
    _wait_for_exit_unreaped(process, deadline)
    with _defer_launch_sigint():
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return process.wait()


def _kill_and_wait(
    process: subprocess.Popen,
    launch_state: _LaunchState | None = None,
) -> None:
    with _defer_launch_sigint():
        if process.returncode is not None:
            return
        try:
            status = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        except ChildProcessError:
            # An external reaper has already released the PID. Never signal it.
            process.wait()
            return

        if launch_state is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            return

        if launch_state.direct:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
        elif status is None:
            try:
                os.kill(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                _wait_for_exit_unreaped(process, time.perf_counter() + 0.5)
            except subprocess.TimeoutExpired:
                # The session leader remains unreaped, so this group ID
                # cannot be reused. The session scan below covers other groups.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
        try:
            # A supervisor killed externally cannot clean its target's
            # descendants. The unreaped session leader pins the session ID.
            _kill_session_members(process.pid)
        finally:
            process.wait()
