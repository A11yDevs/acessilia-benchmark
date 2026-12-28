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
                    cap_seconds=True,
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
                    cap_seconds=True,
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
            returncode = process.poll()
            if returncode in (-signal.SIGALRM, -signal.SIGKILL) and (
                "deadline" in locals() and time.perf_counter() >= deadline
            ):
                timing.timed_out = True
            _kill_and_wait(process, launch_state, ack_read)
        except KeyboardInterrupt:
            # A timeout can be interrupted before either killpg or wait completes.
            if process is not None:
                _kill_and_wait(process, launch_state, ack_read)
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
    cap_seconds: bool = False,
    completion_fd: int | None = None,
    launch_state: _LaunchState | None = None,
) -> ProcessResult:
    timed_out = timing.timed_out
    completion = None
    try:
        code = process.wait(timeout=max(0.0, deadline - time.perf_counter()))
    except subprocess.TimeoutExpired:
        # The target may have finished before the deadline while the
        # supervisor is still cleaning up. Its completion frame is sent
        # before cleanup, so allow the supervisor a short grace to report it.
        if launch_state is not None and launch_state.target_pid is not None:
            with selectors.DefaultSelector() as selector:
                selector.register(completion_fd, selectors.EVENT_READ)
                if selector.select(0.1):
                    completion = _read_completion(completion_fd, started, deadline)
        if completion is not None:
            try:
                process.wait(timeout=0.75)
            except subprocess.TimeoutExpired:
                _kill_and_wait(process, launch_state, completion_fd)
            code = completion[1]
        else:
            timing.timed_out = True
            _kill_and_wait(process, launch_state, completion_fd)
            code = -signal.SIGKILL
            timed_out = True
    if completion is None:
        completion = _read_completion(completion_fd, started, deadline)
    if completion is not None:
        seconds, child_returncode, supervisor_timeout = completion
        code = child_returncode
        timing.timed_out = timing.timed_out or supervisor_timeout
        if code < 0:
            _kill_and_wait(process, launch_state, completion_fd)
        if seconds >= deadline - started:
            timing.timed_out = True
            _kill_and_wait(process, launch_state, completion_fd)
            code = -signal.SIGKILL
            timed_out = True
    else:
        seconds = time.perf_counter() - started
        if code < 0:
            _kill_and_wait(process, launch_state, completion_fd)
    if (
        completion is None
        and not timed_out
        and code in (-signal.SIGALRM, -signal.SIGKILL)
        and time.perf_counter() >= deadline
    ):
        timing.timed_out = True
        _kill_and_wait(process, launch_state, completion_fd)
        code = -signal.SIGKILL
        timed_out = True
    if timing.timed_out:
        _kill_and_wait(process, launch_state, completion_fd)
        code = -signal.SIGKILL
        timed_out = True
    if cap_seconds:
        seconds = min(seconds, max(0.0, deadline - started))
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
                    _read_exact(ack_fd, 12)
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
    prepare_receipt()
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        remove_receipt()
        send_status(b'\x00')
        os._exit(124)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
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

# Linux lets the supervisor reap orphaned descendants and lets a target die
# with its supervisor even if the latter is externally killed.
libc = ctypes.CDLL(None, use_errno=True)
def prctl(option, value):
    if libc.prctl(option, value, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))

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
        for name in ('SIGPIPE', 'SIGXFZ', 'SIGXFSZ'):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), signal.SIG_DFL)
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
if launch_error:
    os.waitpid(child_pid, 0)
    target_pid = None
    remove_receipt()
    send_status(b'\x04' + struct.pack('!I', len(launch_error)) + launch_error)
    os._exit(127)
if not stop_requested:
    send_status(b'\x01')
_, status = os.waitpid(child_pid, 0)
finished = time.perf_counter()
returncode = os.waitstatus_to_exitcode(status)
signal.setitimer(signal.ITIMER_REAL, 0)
# Report the target's completion before cleanup, which may take longer
# than the target's remaining time budget.
send_status((b'\x06' if deadline_reached else b'\x02')
            + struct.pack('!di', finished, returncode))
# Terminate remaining members of the owned group before leaving. Orphaned
# descendants become our children and are reaped here.
try:
    os.killpg(child_pid, signal.SIGKILL)
except ProcessLookupError:
    pass
target_pid = None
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


def _kill_and_wait(
    process: subprocess.Popen,
    launch_state: _LaunchState | None = None,
    status_fd: int | None = None,
) -> None:
    def kill_group(pid: int) -> None:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    with _defer_launch_sigint():
        if launch_state is None or launch_state.direct:
            # The group may outlive its leader, even after wait() has returned.
            kill_group(process.pid)
            process.wait()
            return

        # Let the supervisor kill and reap its children before it exits.
        # A bounded wait also covers a supervisor stuck before installing
        # its signal handler or a direct exec that ignores SIGTERM.
        if process.poll() is None:
            try:
                process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                kill_group(launch_state.target_pid or process.pid)
                process.kill()
                process.wait()

        if launch_state.target_pid is None and status_fd is not None:
            # The supervisor may have died after announcing the group but
            # before the caller read the announcement.
            os.set_blocking(status_fd, False)
            try:
                first = os.read(status_fd, 1)
                if first == b"\x05":
                    launch_state.target_pid = struct.unpack("!I", _read_exact(status_fd, 4))[0]
            except BlockingIOError:
                pass
            finally:
                os.set_blocking(status_fd, True)
        kill_group(launch_state.target_pid or process.pid)
        process.wait()
