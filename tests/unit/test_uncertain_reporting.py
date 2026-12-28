"""Reports distinguish uncertain launches from confirmed attempts."""

from acessilia_benchmark.reporting import _uncertain_calls, quality_runtime


def test_uncertain_launches_are_aggregated_without_affecting_legacy_rows():
    rows = [
        {"status": "ok", "seconds": 3, "pages": 1, "attempts": 3, "uncertain_attempts": 2},
        {"status": "ok", "seconds": 2, "pages": 1},
    ]

    assert _uncertain_calls(rows) == 2
    assert quality_runtime(rows)["uncertain_calls"] == 2
    assert quality_runtime(rows[1:])["uncertain_calls"] == 0
