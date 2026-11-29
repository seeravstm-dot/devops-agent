"""The loop: observe, decide, act, verify.

The loop itself is simple. What makes it safe to leave running unattended is
what it refuses to do:

**It verifies.** After acting it probes again. "The command exited 0" is not
recovery; HTTP 200 is. An agent that reports success because `docker exec`
returned zero is an agent that reports success during an outage.

**It gives up.** After :attr:`Policy.max_attempts` failed remediations on one
incident it stops acting and only reports. Something it cannot fix is not
improved by trying the same fix forever, and a restart loop turns a degraded
service into a dead one.

**It waits after acting.** A cooldown, so a fix that needs ten seconds to
settle is not interrupted by the next remediation at second two.

**It counts an incident, not a poll.** Consecutive failures belong to one
incident, which resets on the first healthy probe. Otherwise the attempt
budget is spent across unrelated faults hours apart.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .actions import ActionNotAllowed, ActionResult, CommandRunner, execute
from .diagnose import Diagnoser, DiagnosisError
from .telemetry import HealthProbe, Probe

__all__ = ["Policy", "Incident", "AgentRun", "Agent"]

log = logging.getLogger("agent.runner")


@dataclass(frozen=True, slots=True)
class Policy:
    poll_seconds: float = 5.0
    #: Remediation attempts per incident before the agent stops acting.
    max_attempts: int = 3
    #: Quiet period after an action, so a fix has time to take effect.
    cooldown_seconds: float = 15.0
    #: Stop the whole loop after this many polls. ``None`` runs forever;
    #: the demo and the tests set it.
    max_polls: int | None = None
    #: Refuse to act at all. Reports what it *would* have done - the mode to
    #: run in for a week before letting it touch anything.
    dry_run: bool = False


@dataclass
class Incident:
    """One continuous stretch of unhealthy probes."""

    started_at: float
    first_summary: str
    attempts: int = 0
    actions: list[str] = field(default_factory=list)
    resolved_at: float | None = None

    @property
    def resolved(self) -> bool:
        return self.resolved_at is not None

    def duration(self, now: float) -> float:
        return (self.resolved_at or now) - self.started_at


@dataclass
class AgentRun:
    polls: int = 0
    healthy_polls: int = 0
    incidents: list[Incident] = field(default_factory=list)
    actions_taken: int = 0
    actions_refused: int = 0
    recoveries: int = 0
    gave_up: int = 0

    @property
    def current(self) -> Incident | None:
        if self.incidents and not self.incidents[-1].resolved:
            return self.incidents[-1]
        return None

    def __str__(self) -> str:
        return (
            f"{self.polls} polls, {self.healthy_polls} healthy, "
            f"{len(self.incidents)} incident(s), {self.actions_taken} action(s), "
            f"{self.recoveries} recovered, {self.gave_up} given up, "
            f"{self.actions_refused} refused"
        )


class Agent:
    def __init__(
        self,
        probe: HealthProbe,
        diagnoser: Diagnoser,
        runner: CommandRunner,
        policy: Policy | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.probe = probe
        self.diagnoser = diagnoser
        self.runner = runner
        self.policy = policy or Policy()
        self._sleep = sleep
        self._now = clock
        self.run_state = AgentRun()
        self._stop = False

    def stop(self) -> None:
        """Finish the current cycle and return. Wired to SIGINT and SIGTERM."""
        self._stop = True

    def run(self) -> AgentRun:
        policy = self.policy
        log.info(
            "watching %s (every %.0fs, max %d attempts per incident%s)",
            self.probe.url,
            policy.poll_seconds,
            policy.max_attempts,
            ", DRY RUN" if policy.dry_run else "",
        )

        while not self._stop:
            if policy.max_polls is not None and self.run_state.polls >= policy.max_polls:
                break

            acted = self.tick()
            if self._stop:
                break
            self._sleep(policy.cooldown_seconds if acted else policy.poll_seconds)

        log.info("stopped: %s", self.run_state)
        return self.run_state

    def tick(self) -> bool:
        """One observe-decide-act cycle. Returns whether an action was taken."""
        state = self.run_state
        probe = self.probe.sample()
        state.polls += 1

        if probe.healthy:
            state.healthy_polls += 1
            self._close_incident(probe)
            return False

        incident = state.current
        if incident is None:
            incident = Incident(started_at=probe.timestamp, first_summary=probe.summary)
            state.incidents.append(incident)
            log.warning("incident opened: %s", probe.summary)

        if incident.attempts >= self.policy.max_attempts:
            # Already tried everything allowed. Keep observing and reporting,
            # stop acting: a restart loop makes a degraded service dead.
            log.error(
                "incident unresolved after %d attempt(s); no longer acting. %s",
                incident.attempts,
                probe.summary,
            )
            return False

        return self._remediate(probe, incident)

    def _remediate(self, probe: Probe, incident: Incident) -> bool:
        try:
            request = self.diagnoser.diagnose(probe)
        except DiagnosisError as exc:
            log.error("no diagnosis available: %s", exc)
            return False

        if request.is_noop:
            log.info("diagnosis says do nothing: %s", request.reason)
            return False

        log.warning(
            "remediation %s (%s): %s", request.action, request.source, request.reason
        )

        if self.policy.dry_run:
            log.warning("dry run: not executing %s", request.action)
            incident.attempts += 1
            incident.actions.append(f"{request.action} (dry run)")
            return True

        incident.attempts += 1
        try:
            result = execute(request, self.runner)
        except ActionNotAllowed as exc:
            # The whole point of the allowlist, reached. Counted separately
            # so "the model asked for something it may not do" is visible in
            # the summary rather than buried in the log.
            self.run_state.actions_refused += 1
            incident.actions.append(f"{request.action} (refused)")
            log.error("refused: %s", exc)
            return False

        self.run_state.actions_taken += 1
        incident.actions.append(request.action)
        self._verify(result, incident)
        return True

    def _verify(self, result: ActionResult, incident: Incident) -> None:
        """Probe again. The command's exit code is not evidence of recovery."""
        if not result.ok:
            log.error(
                "action %s exited %d: %s",
                result.request.action,
                result.returncode,
                (result.stderr or result.stdout).strip()[:200],
            )

        settle = _settle_seconds(result)
        if settle:
            self._sleep(settle)

        after = self.probe.sample()
        if after.healthy:
            incident.resolved_at = after.timestamp
            self.run_state.recoveries += 1
            log.info(
                "recovered after %s: HTTP %s (incident lasted %.0fs)",
                result.request.action,
                after.status_code,
                incident.duration(after.timestamp),
            )
        else:
            log.warning(
                "still unhealthy after %s: %s", result.request.action, after.summary
            )
            if incident.attempts >= self.policy.max_attempts:
                self.run_state.gave_up += 1

    def _close_incident(self, probe: Probe) -> None:
        incident = self.run_state.current
        if incident is None:
            return
        incident.resolved_at = probe.timestamp
        log.info(
            "incident closed after %.0fs (%s)",
            incident.duration(probe.timestamp),
            ", ".join(incident.actions) or "no action needed",
        )


def _settle_seconds(result: ActionResult) -> float:
    from .actions import ACTIONS

    action = ACTIONS.get(result.request.action)
    return action.settle_seconds if action else 0.0
