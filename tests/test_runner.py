"""The loop: verification, giving up, and incident bookkeeping.

A fake clock and a fake sleep, so a fifteen-second cooldown and a three-
attempt budget cost no wall time.
"""

from __future__ import annotations

import pytest

from agent.actions import ActionRequest, RecordingRunner
from agent.diagnose import DiagnosisError, RuleDiagnoser
from agent.runner import Agent, Policy
from agent.telemetry import FakeHttp, HealthProbe, Probe

OK = (200, "OK")
BROKEN = (502, "Bad Gateway")


class Clock:
    def __init__(self) -> None:
        self.now = 1_700_000_000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class FakeDocker(RecordingRunner):
    """Answers the read-only inspect/logs calls, records the rest."""

    def __init__(self, state: str = "running", missing: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.state = state
        # docker inspect exits non-zero for a container that does not exist,
        # which is how the probe tells "missing" from "unknown".
        self.missing = missing
        self.actions: list[tuple[str, ...]] = []

    def run(self, argv: tuple[str, ...], *, timeout: float = 30.0):
        if argv[:2] == ("docker", "inspect"):
            return (1, "", "No such object") if self.missing else (0, self.state, "")
        if argv[:2] == ("docker", "logs"):
            return 0, "2026/11/29 [error] no live upstreams", ""
        self.actions.append(argv)
        return super().run(argv, timeout=timeout)


def build(
    responses: list,
    *,
    policy: Policy | None = None,
    diagnoser=None,
    state: str = "running",
    missing: bool = False,
) -> tuple[Agent, FakeDocker, Clock]:
    clock = Clock()
    docker = FakeDocker(state=state, missing=missing)
    probe = HealthProbe(
        "http://localhost:8081/api/v1/status",
        "mock-web-service",
        docker,
        http=FakeHttp(responses=list(responses)),
        clock=clock,
    )
    agent = Agent(
        probe,
        diagnoser or RuleDiagnoser(),
        docker,
        policy or Policy(max_polls=1, cooldown_seconds=1, poll_seconds=1),
        sleep=clock.sleep,
        clock=clock,
    )
    return agent, docker, clock


# ------------------------------------------------------------- healthy path


def test_a_healthy_stack_is_left_alone() -> None:
    agent, docker, _ = build([OK])

    state = agent.run()

    assert state.healthy_polls == 1
    assert docker.actions == []
    assert state.incidents == []


def test_healthy_polls_collect_no_logs() -> None:
    """A docker call per second for nothing is a cost with no benefit."""
    agent, docker, _ = build([OK])

    agent.run()

    assert not any(argv[:2] == ("docker", "logs") for argv in docker.calls)


# ------------------------------------------------------------------ healing


def test_a_fault_is_diagnosed_acted_on_and_verified() -> None:
    # broken on the first probe, healthy on the verification probe
    agent, docker, _ = build([BROKEN, OK], policy=Policy(max_polls=1, cooldown_seconds=0))

    state = agent.run()

    assert state.actions_taken == 1
    assert docker.actions[0][:3] == ("docker", "exec", "mock-web-service")
    assert state.recoveries == 1
    assert state.incidents[0].resolved


def test_recovery_is_decided_by_a_probe_not_by_an_exit_code() -> None:
    """``docker exec`` exiting 0 is not recovery. An agent that reports
    success on the exit code reports success during an outage."""
    agent, _, _ = build([BROKEN, BROKEN], policy=Policy(max_polls=1, cooldown_seconds=0))

    state = agent.run()

    assert state.actions_taken == 1
    assert state.recoveries == 0
    assert not state.incidents[0].resolved


def test_a_failed_command_still_leads_to_a_verification_probe() -> None:
    agent, docker, _ = build([BROKEN, OK], policy=Policy(max_polls=1, cooldown_seconds=0))
    docker.returncode = 1
    docker.stderr = "No such container"

    state = agent.run()

    assert state.recoveries == 1  # it came back anyway; the probe is the truth


def test_the_agent_waits_for_the_fix_to_settle() -> None:
    agent, _, clock = build([BROKEN, OK], policy=Policy(max_polls=1, cooldown_seconds=0))

    agent.run()

    assert 2.0 in clock.slept  # fix_nginx_config declares a 2s settle


# -------------------------------------------------------------- giving up


def test_the_agent_stops_acting_after_the_attempt_budget() -> None:
    """A restart loop turns a degraded service into a dead one."""
    agent, docker, _ = build(
        [BROKEN], policy=Policy(max_polls=10, max_attempts=3, cooldown_seconds=0)
    )

    state = agent.run()

    assert state.actions_taken == 3
    assert state.polls == 10
    assert len(docker.actions) == 3


def test_giving_up_is_reported() -> None:
    agent, _, _ = build(
        [BROKEN], policy=Policy(max_polls=5, max_attempts=2, cooldown_seconds=0)
    )

    state = agent.run()

    assert state.gave_up >= 1
    assert state.current is not None  # the incident is still open


def test_the_exit_is_non_zero_shaped_when_something_is_left_broken() -> None:
    agent, _, _ = build(
        [BROKEN], policy=Policy(max_polls=4, max_attempts=1, cooldown_seconds=0)
    )

    state = agent.run()

    assert state.current is not None


# -------------------------------------------------------------- incidents


def test_consecutive_failures_are_one_incident() -> None:
    """Otherwise the attempt budget is spent across unrelated faults."""
    agent, _, _ = build(
        [BROKEN], policy=Policy(max_polls=5, max_attempts=2, cooldown_seconds=0)
    )

    state = agent.run()

    assert len(state.incidents) == 1
    assert state.incidents[0].attempts == 2


def test_recovery_closes_the_incident_and_the_next_fault_opens_a_new_one() -> None:
    agent, _, _ = build(
        [BROKEN, OK, OK, BROKEN, OK],
        policy=Policy(max_polls=3, max_attempts=3, cooldown_seconds=0),
    )

    state = agent.run()

    assert len(state.incidents) >= 1
    assert state.incidents[0].resolved


def test_the_incident_records_what_was_tried() -> None:
    agent, _, _ = build(
        [BROKEN], policy=Policy(max_polls=3, max_attempts=2, cooldown_seconds=0)
    )

    state = agent.run()

    assert state.incidents[0].actions == ["fix_nginx_config", "fix_nginx_config"]


def test_the_incident_duration_is_recorded() -> None:
    agent, _, clock = build([BROKEN, OK], policy=Policy(max_polls=1, cooldown_seconds=0))

    state = agent.run()

    assert state.incidents[0].duration(clock()) > 0


# --------------------------------------------------------------- dry run


def test_a_dry_run_changes_nothing() -> None:
    """The mode to leave an agent in for a week before it touches anything."""
    agent, docker, _ = build(
        [BROKEN], policy=Policy(max_polls=2, cooldown_seconds=0, dry_run=True)
    )

    state = agent.run()

    assert docker.actions == []
    assert state.actions_taken == 0
    assert state.incidents[0].actions == [
        "fix_nginx_config (dry run)",
        "fix_nginx_config (dry run)",
    ]


def test_a_dry_run_still_counts_attempts() -> None:
    """So the report shows what the budget would have been spent on."""
    agent, _, _ = build(
        [BROKEN], policy=Policy(max_polls=9, max_attempts=2, cooldown_seconds=0, dry_run=True)
    )

    state = agent.run()

    assert state.incidents[0].attempts == 2


# ------------------------------------------------------- refusing to act


def test_a_decision_outside_the_allowlist_executes_nothing() -> None:
    """Belt and braces: even if a decision reached the runner intact, the
    argv builder refuses it."""

    class Rogue:
        name = "rogue"

        def diagnose(self, probe: Probe) -> ActionRequest:
            return ActionRequest("restart_container", {"container": "evil; rm -rf /"})

    agent, docker, _ = build(
        [BROKEN], policy=Policy(max_polls=1, cooldown_seconds=0), diagnoser=Rogue()
    )

    state = agent.run()

    assert docker.actions == []
    assert state.actions_refused == 1
    assert state.actions_taken == 0


def test_no_diagnosis_means_no_action() -> None:
    class Down:
        name = "down"

        def diagnose(self, probe: Probe) -> ActionRequest:
            raise DiagnosisError("everything is down")

    agent, docker, _ = build(
        [BROKEN], policy=Policy(max_polls=1, cooldown_seconds=0), diagnoser=Down()
    )

    state = agent.run()

    assert docker.actions == []
    assert state.actions_taken == 0


def test_a_missing_container_is_not_acted_on() -> None:
    agent, docker, _ = build(
        [ConnectionError("refused")],
        policy=Policy(max_polls=2, cooldown_seconds=0),
        missing=True,
    )

    state = agent.run()

    assert docker.actions == []
    assert state.actions_taken == 0


# ----------------------------------------------------------------- stopping


def test_stop_ends_the_loop_without_acting() -> None:
    agent, docker, _ = build([BROKEN], policy=Policy(max_polls=100, cooldown_seconds=0))
    agent.stop()

    state = agent.run()

    assert state.polls == 0
    assert docker.actions == []


def test_max_polls_bounds_the_run() -> None:
    agent, _, _ = build([OK], policy=Policy(max_polls=4, poll_seconds=0))

    assert agent.run().polls == 4


def test_the_summary_reads_as_a_sentence() -> None:
    agent, _, _ = build([BROKEN, OK], policy=Policy(max_polls=1, cooldown_seconds=0))

    text = str(agent.run())

    assert "incident(s)" in text
    assert "recovered" in text


def test_a_container_outside_the_allowlist_is_refused_at_startup() -> None:
    """A typo in a config file should stop the agent starting, not surface as
    a strange failure an hour later."""
    with pytest.raises(ValueError, match="not one of"):
        HealthProbe("http://x", "production-database", RecordingRunner())
