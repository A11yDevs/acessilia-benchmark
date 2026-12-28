"""Check timeout bounds without relying on clock rounding."""

from acessilia_benchmark import processes


def test_timeout_seconds_do_not_exceed_requested_limit(monkeypatch):
    started = 1000.0
    timeout = 0.08
    deadline = started + timeout
    assert deadline - started > timeout
    state = processes._LaunchState(completion=(deadline, -9, True))
    timing = processes.ProcessTiming()
    monkeypatch.setattr(processes, "_wait_for_supervisor_exit", lambda *args, **kwargs: 0)
    monkeypatch.setattr(processes, "_kill_and_wait", lambda *args: None)

    result = processes._wait_for_result(
        None, started, deadline, timing, cap_seconds=timeout, launch_state=state
    )

    assert result.timed_out
    assert result.seconds == timing.seconds == timeout
