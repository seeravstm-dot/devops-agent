"""Deciding what is wrong and which allowlisted action to take.

Two diagnosers, tried in order, and the order is the design:

:class:`LlmDiagnoser`
    Reads the logs and explains the fault. Good at "nginx is up but the
    config has no matching location block" - a sentence no rule was written
    for. Needs a network and an API key, and sometimes returns prose.

:class:`RuleDiagnoser`
    A handful of ``if`` statements over the probe. Never down, never wrong in
    a surprising way, and covers the faults that were anticipated.

The chain runs the model first and falls back to rules, so a provider outage
degrades the agent's *reasoning* rather than stopping it from healing
anything. An agent that stops working when its model endpoint is unreachable
is worse than no agent, because somebody is relying on it.

Whatever the model returns is a **name from a list**, validated here against
:data:`agent.actions.ACTIONS` before it goes anywhere near a subprocess. The
checks below are the second time that happens; :func:`agent.actions.build_argv`
is the first and the one that cannot be bypassed.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Protocol

from .actions import ACTIONS, ActionRequest, action_names
from .telemetry import Probe

__all__ = [
    "Diagnoser",
    "DiagnosisError",
    "RuleDiagnoser",
    "LlmDiagnoser",
    "DiagnoserChain",
    "parse_decision",
    "build_prompt",
]

log = logging.getLogger("agent.diagnose")

PROMPT = """You are diagnosing a fault in a small Docker stack and choosing one
remediation step.

Reply with one JSON object and nothing else:

  {{"status": "ANOMALY" | "OK",
    "action": one of {actions},
    "params": {{"container": "<container name from the telemetry>"}},
    "reason": "<one sentence>"}}

Rules:
- "action" must be exactly one of the names listed above. You cannot write a
  shell command; anything that is not one of those names will be discarded.
- Prefer the smallest action that could work: reload before restart.
- If the stack looks healthy, answer with action "none".
- Omit "params" for the action "none".

Telemetry:
{telemetry}"""

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class DiagnosisError(Exception):
    """No usable decision could be obtained from this diagnoser."""


class Diagnoser(Protocol):
    name: str

    def diagnose(self, probe: Probe) -> ActionRequest: ...


def build_prompt(probe: Probe) -> str:
    return PROMPT.format(
        actions=", ".join(repr(name) for name in action_names()),
        telemetry=probe.as_prompt_json(),
    )


def parse_decision(text: str, *, source: str) -> ActionRequest:
    """Turn a model's reply into a validated request, or raise.

    Tolerant about the wrapping - a fenced block, a sentence either side -
    and strict about the content. Tolerance here costs nothing because the
    action name is checked against the allowlist either way; strictness about
    the name is the entire safety property.
    """
    if not text or not text.strip():
        raise DiagnosisError("empty reply")

    candidate = text.strip()
    fenced = _FENCE.search(candidate)
    if fenced:
        candidate = fenced.group(1).strip()
    else:
        obj = _OBJECT.search(candidate)
        if obj:
            candidate = obj.group(0)

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise DiagnosisError(f"reply is not JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise DiagnosisError(f"reply is {type(payload).__name__}, expected an object")

    action = payload.get("action")
    if not isinstance(action, str):
        raise DiagnosisError("reply has no string 'action'")
    action = action.strip()

    if action not in ACTIONS:
        # The important rejection. A model that returns
        # "restart_container; rm -rf /" is refused here as an unknown name,
        # and would be refused again when the argv is built.
        raise DiagnosisError(
            f"action {action!r} is not on the allowlist ({', '.join(action_names())})"
        )

    raw_params = payload.get("params") or {}
    if not isinstance(raw_params, dict):
        raise DiagnosisError("'params' must be an object")
    params = {
        str(key): value for key, value in raw_params.items() if isinstance(value, str)
    }

    reason = payload.get("reason")
    return ActionRequest(
        action=action,
        params=params,
        reason=str(reason)[:300] if reason else "",
        source=source,
    )


class RuleDiagnoser:
    """Deterministic rules over the probe. Cannot fail, never surprises."""

    name = "rules"

    def diagnose(self, probe: Probe) -> ActionRequest:
        if probe.healthy:
            return ActionRequest("none", reason="stack is healthy", source=self.name)

        if probe.container_state in {"exited", "dead", "created"}:
            return ActionRequest(
                "restart_container",
                {"container": probe.container},
                reason=f"container is {probe.container_state}, so nothing can serve",
                source=self.name,
            )

        if probe.container_state == "missing":
            # Nothing to act on: restarting a container that does not exist
            # fails, and the agent would retry it forever.
            return ActionRequest(
                "none",
                reason="container does not exist; this needs a deploy, not a restart",
                source=self.name,
            )

        if probe.status_code in {502, 503, 504}:
            return ActionRequest(
                "fix_nginx_config",
                {"container": probe.container},
                reason=(
                    f"HTTP {probe.status_code} from a running container: the proxy is "
                    "up but its routing is wrong"
                ),
                source=self.name,
            )

        if probe.unreachable:
            return ActionRequest(
                "restart_container",
                {"container": probe.container},
                reason="running container is not answering at all",
                source=self.name,
            )

        return ActionRequest(
            "none",
            reason=f"HTTP {probe.status_code} is not a fault this agent handles",
            source=self.name,
        )


class LlmDiagnoser:
    """An OpenAI-compatible chat endpoint, used for the explanation."""

    name = "llm"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 20.0,
        client: object | None = None,
        label: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._client = client
        if label:
            self.name = label

    def _http(self):
        if self._client is None:
            import httpx

            self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout)
        return self._client

    def diagnose(self, probe: Probe) -> ActionRequest:
        try:
            response = self._http().post(
                "/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    # Zero temperature: the same fault should produce the same
                    # decision. An agent that acts differently on identical
                    # input cannot be reasoned about after an incident.
                    "temperature": 0,
                    "max_tokens": 300,
                    "messages": [{"role": "user", "content": build_prompt(probe)}],
                },
            )
        except Exception as exc:
            raise DiagnosisError(f"{type(exc).__name__}: {exc}") from exc

        if response.status_code >= 400:
            raise DiagnosisError(f"HTTP {response.status_code}: {response.text[:200]}")

        try:
            text = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise DiagnosisError(f"unreadable response: {exc}") from exc

        return parse_decision(text, source=self.name)


class DiagnoserChain:
    """Try each diagnoser in order; the last one should be the rules."""

    name = "chain"

    def __init__(self, diagnosers: Sequence[Diagnoser]) -> None:
        if not diagnosers:
            raise ValueError("a chain needs at least one diagnoser")
        self.diagnosers = list(diagnosers)

    def diagnose(self, probe: Probe) -> ActionRequest:
        errors: list[str] = []

        for diagnoser in self.diagnosers:
            try:
                decision = diagnoser.diagnose(probe)
            except DiagnosisError as exc:
                log.warning("%s could not diagnose: %s", diagnoser.name, exc)
                errors.append(f"{diagnoser.name}: {exc}")
                continue
            except Exception as exc:  # a bug in a diagnoser is not an outage
                log.warning("%s raised %s: %s", diagnoser.name, type(exc).__name__, exc)
                errors.append(f"{diagnoser.name}: {type(exc).__name__}: {exc}")
                continue

            if errors:
                log.info("fell back to %s after %d failure(s)", diagnoser.name, len(errors))
            return decision

        raise DiagnosisError("; ".join(errors))
