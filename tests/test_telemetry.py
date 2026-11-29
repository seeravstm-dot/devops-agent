"""Telemetry: three signals, and why one alone is not enough."""

from __future__ import annotations

import json

import pytest

from agent.actions import RecordingRunner
from agent.telemetry import LOG_LINES, FakeHttp, HealthProbe


class Docker(RecordingRunner):
    def __init__(self, state: str = "running", logs: str = "", missing: bool = False) -> None:
        super().__init__()
        self.state = state
        self.logs = logs
        self.missing = missing

    def run(self, argv: tuple[str, ...], *, timeout: float = 30.0):
        self.calls.append(argv)
        if argv[:2] == ("docker", "inspect"):
            return (1, "", "No such object") if self.missing else (0, self.state + "\n", "")
        if argv[:2] == ("docker", "logs"):
            return 0, self.logs, ""
        return 0, "", ""


def make(responses: list, docker: Docker | None = None) -> tuple[HealthProbe, Docker]:
    docker = docker or Docker()
    probe = HealthProbe(
        "http://localhost:8081/api/v1/status",
        "mock-web-service",
        docker,
        http=FakeHttp(responses=responses),
        clock=lambda: 1_700_000_000.0,
    )
    return probe, docker


def test_a_healthy_response_is_healthy() -> None:
    probe, _ = make([(200, "OK")])

    sample = probe.sample()

    assert sample.healthy
    assert sample.status_code == 200
    assert not sample.unreachable


@pytest.mark.parametrize("status", [200, 201, 204, 301, 302])
def test_2xx_and_3xx_count_as_healthy(status: int) -> None:
    probe, _ = make([(status, "")])

    assert probe.sample().healthy


@pytest.mark.parametrize("status", [400, 404, 500, 502, 503])
def test_4xx_and_5xx_do_not(status: int) -> None:
    probe, _ = make([(status, "")])

    assert not probe.sample().healthy


def test_a_connection_error_is_unreachable_not_a_status() -> None:
    """A refused connection and an HTTP 500 are different faults with
    different fixes, so they must not collapse into one value."""
    probe, _ = make([ConnectionError("connection refused")])

    sample = probe.sample()

    assert sample.unreachable
    assert sample.status_code is None
    assert "ConnectionError" in sample.error


def test_the_container_state_is_collected() -> None:
    probe, _ = make([(502, "")], Docker(state="exited"))

    assert probe.sample().container_state == "exited"


def test_a_container_that_does_not_exist_reads_as_missing() -> None:
    probe, _ = make([(502, "")], Docker(missing=True))

    assert probe.sample().container_state == "missing"


def test_logs_are_collected_only_when_something_is_wrong() -> None:
    probe, docker = make([(200, "OK")], Docker(logs="an error"))
    probe.sample()
    healthy_calls = [c for c in docker.calls if c[:2] == ("docker", "logs")]

    probe2, docker2 = make([(502, "")], Docker(logs="an error"))
    sample = probe2.sample()
    broken_calls = [c for c in docker2.calls if c[:2] == ("docker", "logs")]

    assert healthy_calls == []
    assert len(broken_calls) == 1
    assert sample.logs == "an error"


def test_the_log_tail_is_bounded() -> None:
    probe, docker = make([(502, "")], Docker(logs="x"))
    probe.sample()

    logs_call = next(c for c in docker.calls if c[:2] == ("docker", "logs"))
    assert logs_call == ("docker", "logs", "--tail", str(LOG_LINES), "mock-web-service")


def test_reads_use_argument_vectors_too() -> None:
    """The read path has no shell either, even though it looks harmless."""
    probe, docker = make([(502, "")])
    probe.sample()

    for argv in docker.calls:
        assert isinstance(argv, tuple)
        assert argv[0] == "docker"


def test_the_summary_is_one_readable_line() -> None:
    probe, _ = make([(502, "")], Docker(state="running"))

    assert probe.sample().summary == (
        "HTTP 502 from http://localhost:8081/api/v1/status, container running"
    )


def test_an_unreachable_summary_says_so() -> None:
    probe, _ = make([TimeoutError("timed out")])

    assert "unreachable" in probe.sample().summary


def test_the_prompt_payload_is_valid_json_and_trimmed() -> None:
    probe, _ = make([(502, "y" * 5_000)], Docker(logs="z" * 5_000))

    payload = json.loads(probe.sample().as_prompt_json())

    assert payload["status_code"] == 502
    assert len(payload["response_body"]) == 500
    assert len(payload["recent_logs"]) == 2_000


def test_the_prompt_payload_leaves_out_noise() -> None:
    probe, _ = make([(502, "")])

    payload = json.loads(probe.sample().as_prompt_json())

    assert "latency_ms" not in payload
    assert "timestamp" not in payload


def test_latency_is_measured() -> None:
    probe, _ = make([(200, "OK")])

    assert probe.sample().latency_ms >= 0


def test_an_unknown_container_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="not one of"):
        HealthProbe("http://x", "prod-db", RecordingRunner())
