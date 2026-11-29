"""What the agent is allowed to do, and the reason it cannot do anything else.

This is the module the whole project exists around. An agent that takes a
remediation decision from a language model and runs it is one bad completion
away from running whatever that completion said. The defence is not to check
the command for dangerous substrings - that is a blocklist, and blocklists
lose. It is to never accept a command at all.

So the model's only influence is **which name it picks from a fixed list**.
Every action is defined here as a pre-built argument vector with typed holes,
the holes accept only values from their own allowlists, and nothing is ever
passed to a shell:

* ``subprocess.run(argv, shell=False)`` - no shell, so ``;``, ``&&``, ``$()``
  and backticks are just characters in an argument that no interpreter reads.
* A parameter must match its allowlist exactly. ``container="web; rm -rf /"``
  is not escaped and sanitised, it is rejected.
* An unknown action name is rejected, not guessed at.

The practical test of this design: :mod:`tests.test_actions` feeds the agent
adversarial model output - shell metacharacters, injected names, absent
fields, wrong types - and asserts that the number of commands executed is
zero.
"""

from __future__ import annotations

import logging
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from typing import Protocol

__all__ = [
    "Action",
    "ActionRequest",
    "ActionResult",
    "ActionNotAllowed",
    "ACTIONS",
    "action_names",
    "build_argv",
    "CommandRunner",
    "SubprocessRunner",
    "RecordingRunner",
]

log = logging.getLogger("agent.actions")

#: Container names the agent may touch. Deliberately a literal allowlist and
#: not a pattern: the agent manages a known stack, so "any name that looks
#: safe" is a larger surface than it needs.
KNOWN_CONTAINERS: frozenset[str] = frozenset({"mock-web-service", "mock-postgres-db"})

#: A valid nginx config the agent can restore. It is stored here, in the
#: repository, rather than generated from anything the model said - the model
#: chooses *whether* to restore a config, never what is in it.
HEALTHY_NGINX_CONF = (
    "server { listen 80; "
    "location /api/v1/status { return 200 'OK'; } "
    "location / { return 200 'OK'; } }"
)


class ActionNotAllowed(Exception):
    """A requested action, or one of its parameters, is not on the allowlist."""


@dataclass(frozen=True, slots=True)
class Action:
    """One thing the agent can do, as an argument vector rather than a string.

    ``argv`` holds literal arguments and ``{placeholders}``. A placeholder is
    filled only from ``params``, and only with a value its allowlist accepts,
    so the vector's *shape* is fixed at import time and cannot be changed by
    anything that happens at runtime.
    """

    name: str
    description: str
    argv: tuple[str, ...]
    #: ``param name -> allowed values``. A parameter with no entry here cannot
    #: be supplied at all.
    params: dict[str, frozenset[str]] = field(default_factory=dict)
    #: Seconds to wait before deciding whether this action worked.
    settle_seconds: float = 2.0


ACTIONS: dict[str, Action] = {
    action.name: action
    for action in (
        Action(
            name="none",
            description="Do nothing. The correct answer when the stack is healthy.",
            argv=(),
            settle_seconds=0.0,
        ),
        Action(
            name="fix_nginx_config",
            description=(
                "Rewrite the nginx config with the known-good one from this "
                "repository and reload it in place."
            ),
            argv=(
                "docker",
                "exec",
                "{container}",
                "/bin/sh",
                "-c",
                # This is a single argument to /bin/sh, not a shell line the
                # agent assembles: the config text is a constant above, and
                # {container} is allowlisted, so there is nothing here an
                # outside value can extend.
                f"printf '%s' \"{HEALTHY_NGINX_CONF}\" > /etc/nginx/conf.d/default.conf "
                "&& nginx -s reload",
            ),
            params={"container": frozenset({"mock-web-service"})},
            settle_seconds=2.0,
        ),
        Action(
            name="reload_nginx",
            description="Reload nginx without changing its config.",
            argv=("docker", "exec", "{container}", "nginx", "-s", "reload"),
            params={"container": frozenset({"mock-web-service"})},
            settle_seconds=2.0,
        ),
        Action(
            name="restart_container",
            description="Restart a container. Heavier than a reload; try a reload first.",
            argv=("docker", "restart", "{container}"),
            params={"container": KNOWN_CONTAINERS},
            settle_seconds=5.0,
        ),
    )
}


def action_names() -> list[str]:
    """The names a diagnoser may choose from. Also goes into the prompt."""
    return sorted(ACTIONS)


@dataclass(frozen=True, slots=True)
class ActionRequest:
    """A decision: which action, with which parameters, and why."""

    action: str
    params: dict[str, str] = field(default_factory=dict)
    reason: str = ""
    source: str = "unknown"

    @property
    def is_noop(self) -> bool:
        return self.action == "none"


@dataclass(frozen=True, slots=True)
class ActionResult:
    request: ActionRequest
    argv: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def command(self) -> str:
        """The command, quoted, for logs only. Never used to execute."""
        return shlex.join(self.argv)


def build_argv(request: ActionRequest) -> tuple[str, ...]:
    """Turn a request into an argument vector, or refuse it.

    Every rejection path matters, so each raises with its own reason rather
    than returning an empty vector that a caller might treat as "nothing to
    do".
    """
    action = ACTIONS.get(request.action)
    if action is None:
        raise ActionNotAllowed(
            f"action {request.action!r} is not on the allowlist "
            f"({', '.join(action_names())})"
        )

    unexpected = set(request.params) - set(action.params)
    if unexpected:
        raise ActionNotAllowed(
            f"action {action.name!r} takes no parameter(s) {sorted(unexpected)}"
        )

    argv: list[str] = []
    for token in action.argv:
        match = re.fullmatch(r"\{(\w+)\}", token)
        if match is None:
            argv.append(token)  # a literal from this file
            continue

        key = match.group(1)
        value = request.params.get(key)
        if value is None:
            raise ActionNotAllowed(f"action {action.name!r} needs parameter {key!r}")
        if not isinstance(value, str):
            raise ActionNotAllowed(
                f"parameter {key!r} must be a string, got {type(value).__name__}"
            )
        allowed = action.params[key]
        if value not in allowed:
            # Not escaped, not sanitised: rejected. Sanitising is a guess
            # about what the shell would have done, and there is no shell.
            raise ActionNotAllowed(
                f"parameter {key}={value!r} is not allowed "
                f"(allowed: {', '.join(sorted(allowed))})"
            )
        argv.append(value)

    return tuple(argv)


class CommandRunner(Protocol):
    """Runs an argument vector. Swapped for a recorder in the tests."""

    def run(self, argv: tuple[str, ...], *, timeout: float) -> tuple[int, str, str]: ...


class SubprocessRunner:
    """The real one. ``shell=False`` is the point of the whole module."""

    def run(self, argv: tuple[str, ...], *, timeout: float = 30.0) -> tuple[int, str, str]:
        completed = subprocess.run(  # noqa: S603 - argv is built from allowlists
            list(argv),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return completed.returncode, completed.stdout, completed.stderr


@dataclass
class RecordingRunner:
    """Records what would have run. Used by the tests and the offline demo."""

    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def run(self, argv: tuple[str, ...], *, timeout: float = 30.0) -> tuple[int, str, str]:
        self.calls.append(argv)
        return self.returncode, self.stdout, self.stderr

    @property
    def executed(self) -> int:
        return len(self.calls)


def execute(
    request: ActionRequest, runner: CommandRunner, *, timeout: float = 30.0
) -> ActionResult:
    """Validate, then run. There is no path to ``runner`` that skips the check."""
    argv = build_argv(request)
    if not argv:  # the "none" action
        return ActionResult(request, (), returncode=0)

    log.info("executing %s: %s", request.action, shlex.join(argv))
    returncode, stdout, stderr = runner.run(argv, timeout=timeout)
    return ActionResult(request, argv, returncode, stdout, stderr)
