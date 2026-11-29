"""Collecting what the stack is doing, before anything decides what to do.

Three signals, because any one of them alone misleads:

* **The HTTP response.** What a user would get. A 502 is the symptom.
* **The container's state.** A 502 from a *running* nginx is a configuration
  fault; a 502 from a stopped container is a different problem with a
  different fix. Without this, the agent reloads the config of a container
  that is not there.
* **Recent log lines.** The only signal that says *why*, and the only one
  worth sending to a model.

Everything here is read-only and goes through the same argument-vector
discipline as :mod:`agent.actions`: no shell, allowlisted container names.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from .actions import KNOWN_CONTAINERS, CommandRunner

__all__ = ["Probe", "HttpClient", "HttpxClient", "FakeHttp", "HealthProbe", "LOG_LINES"]

log = logging.getLogger("agent.telemetry")

#: How many log lines to collect. Enough to see a stack trace, few enough to
#: fit in a prompt without crowding out the rest of it.
LOG_LINES = 40


@dataclass(frozen=True, slots=True)
class Probe:
    """One observation of the stack."""

    timestamp: float
    url: str
    status_code: int | None
    body: str = ""
    error: str | None = None
    latency_ms: float = 0.0
    container: str = ""
    container_state: str = "unknown"  # running | exited | missing | unknown
    logs: str = ""

    @property
    def healthy(self) -> bool:
        return self.status_code is not None and 200 <= self.status_code < 400

    @property
    def unreachable(self) -> bool:
        """Nothing answered at all - connection refused, DNS, timeout."""
        return self.status_code is None

    @property
    def summary(self) -> str:
        status = "unreachable" if self.unreachable else f"HTTP {self.status_code}"
        return f"{status} from {self.url}, container {self.container_state}"

    def as_prompt_json(self) -> str:
        """The subset worth sending to a model.

        Deliberately not the whole object: the timestamp and latency add
        nothing to a diagnosis and the body can be large.
        """
        return json.dumps(
            {
                "url": self.url,
                "status_code": self.status_code,
                "error": self.error,
                "response_body": self.body[:500],
                "container": self.container,
                "container_state": self.container_state,
                "recent_logs": self.logs[-2000:],
            },
            indent=2,
        )


class HttpClient(Protocol):
    def get(self, url: str, *, timeout: float) -> tuple[int, str]: ...


class HttpxClient:
    """The real HTTP probe."""

    def get(self, url: str, *, timeout: float = 5.0) -> tuple[int, str]:
        import httpx

        response = httpx.get(url, timeout=timeout, follow_redirects=False)
        return response.status_code, response.text


@dataclass
class FakeHttp:
    """A scriptable HTTP layer for the tests and the offline demo.

    ``responses`` is consumed one entry per call, and the last entry repeats
    once the list runs out - which is what makes "broken, broken, then fixed"
    easy to express.
    """

    responses: list[tuple[int, str] | Exception] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)

    def get(self, url: str, *, timeout: float = 5.0) -> tuple[int, str]:
        self.calls.append(url)
        if not self.responses:
            raise ConnectionError("no scripted response")
        entry = self.responses[0] if len(self.responses) == 1 else self.responses.pop(0)
        if isinstance(entry, Exception):
            raise entry
        return entry


class HealthProbe:
    def __init__(
        self,
        url: str,
        container: str,
        runner: CommandRunner,
        *,
        http: HttpClient | None = None,
        timeout: float = 5.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if container not in KNOWN_CONTAINERS:
            # Caught at construction rather than at the first probe: a typo in
            # a config file should stop the agent starting, not surface as a
            # strange failure an hour later.
            raise ValueError(
                f"container {container!r} is not one of {sorted(KNOWN_CONTAINERS)}"
            )
        self.url = url
        self.container = container
        self.runner = runner
        self.http = http or HttpxClient()
        self.timeout = timeout
        self._now = clock

    def sample(self) -> Probe:
        started = time.monotonic()
        status: int | None = None
        body = ""
        error: str | None = None

        try:
            status, body = self.http.get(self.url, timeout=self.timeout)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        latency_ms = (time.monotonic() - started) * 1000
        state = self.container_state()

        return Probe(
            timestamp=self._now(),
            url=self.url,
            status_code=status,
            body=body,
            error=error,
            latency_ms=latency_ms,
            container=self.container,
            container_state=state,
            # Logs only when something is wrong: collecting them on every
            # healthy poll is a docker call per second for nothing.
            logs="" if (status is not None and 200 <= status < 400) else self.recent_logs(),
        )

    def container_state(self) -> str:
        argv = (
            "docker",
            "inspect",
            "--format",
            "{{.State.Status}}",
            self.container,
        )
        code, out, _ = self.runner.run(argv, timeout=10.0)
        if code != 0:
            return "missing"
        return out.strip() or "unknown"

    def recent_logs(self) -> str:
        argv = ("docker", "logs", "--tail", str(LOG_LINES), self.container)
        code, out, err = self.runner.run(argv, timeout=10.0)
        if code != 0:
            return ""
        # docker writes container stderr to our stderr, and that is usually
        # where the interesting line is.
        return (out + err).strip()
