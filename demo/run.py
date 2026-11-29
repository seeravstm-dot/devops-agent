"""The whole loop against a simulated stack.

    python -m demo.run

No Docker, no network, no API key. The HTTP probe and the container runtime
are fakes; everything else — the telemetry, the diagnosis, the allowlist, the
verification, the attempt budget — is the code that runs in production.

Four scenarios, in order: a fault that heals, a fault that does not, a model
returning a command instead of a name, and a dry run.
"""

from __future__ import annotations

import logging
import sys

from agent.actions import ActionRequest, RecordingRunner
from agent.diagnose import DiagnoserChain, DiagnosisError, RuleDiagnoser, parse_decision
from agent.runner import Agent, Policy
from agent.telemetry import FakeHttp, HealthProbe, Probe

OK = (200, "OK")
BROKEN = (502, "Bad Gateway - simulated fault")


class FakeDocker(RecordingRunner):
    """Answers inspect and logs; records anything that would change the stack."""

    def __init__(self, state: str = "running") -> None:
        super().__init__()
        self.state = state
        self.actions: list[tuple[str, ...]] = []

    def run(self, argv: tuple[str, ...], *, timeout: float = 30.0):
        if argv[:2] == ("docker", "inspect"):
            return 0, self.state, ""
        if argv[:2] == ("docker", "logs"):
            return 0, "2026/11/29 14:02:11 [error] 7#7: no live upstreams while connecting", ""
        self.actions.append(argv)
        return 0, "", ""


class Clock:
    def __init__(self) -> None:
        self.now = 1_700_000_000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def banner(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


def build(responses: list, policy: Policy, diagnoser=None) -> tuple[Agent, FakeDocker]:
    clock = Clock()
    docker = FakeDocker()
    probe = HealthProbe(
        "http://localhost:8081/api/v1/status",
        "mock-web-service",
        docker,
        http=FakeHttp(responses=list(responses)),
        clock=clock,
    )
    agent = Agent(
        probe,
        diagnoser or DiagnoserChain([RuleDiagnoser()]),
        docker,
        policy,
        sleep=clock.sleep,
        clock=clock,
    )
    return agent, docker


def report(state, docker: FakeDocker) -> None:
    print(f"\n  result: {state}")
    if docker.actions:
        print("  commands the agent ran:")
        for argv in docker.actions:
            print(f"    {' '.join(argv)[:110]}")
    else:
        print("  commands the agent ran: none")


def main() -> None:
    # Onto stdout, so the log lines appear between the sections they belong
    # to rather than all at once ahead of them.
    logging.basicConfig(
        level=logging.INFO,
        format="  %(levelname)-7s %(message)s",
        stream=sys.stdout,
        force=True,
    )

    banner("1. A 502 from a running container, which the fix resolves")
    print("  The agent probes, sees the fault, picks an action, runs it, and then")
    print("  probes again. The exit code of the command is not evidence.\n")
    agent, docker = build([BROKEN, OK], Policy(max_polls=1, cooldown_seconds=0))
    report(agent.run(), docker)

    banner("2. A fault that does not resolve")
    print("  After the attempt budget the agent stops acting and only reports.")
    print("  A restart loop turns a degraded service into a dead one.\n")
    agent, docker = build(
        [BROKEN], Policy(max_polls=6, max_attempts=3, cooldown_seconds=0)
    )
    report(agent.run(), docker)

    banner("3. The model returns a command instead of a name")
    print("  This is the case the project exists for. Four hostile replies:\n")
    for hostile in (
        '{"action": "restart_container; rm -rf /"}',
        '{"action": "docker rm -f mock-web-service"}',
        '{"action": "restart_container", "params": {"container": "$(whoami)"}}',
        "I would run: sudo rm -rf /var/lib/docker",
    ):
        try:
            decision = parse_decision(hostile, source="llm")
        except DiagnosisError as exc:
            print(f"    {hostile[:52]:<54} -> refused: {exc}"[:150])
            continue
        # Parsed, so the name was legitimate. The argv builder still has to
        # accept the parameters.
        from agent.actions import ActionNotAllowed, build_argv

        try:
            build_argv(decision)
        except ActionNotAllowed as exc:
            print(f"    {hostile[:52]:<54} -> refused: {exc}"[:150])
        else:
            print(f"    {hostile[:52]:<54} -> ALLOWED (this would be a bug)")

    print("\n  And end to end, with a diagnoser that insists on a hostile value:")

    class Rogue:
        name = "rogue"

        def diagnose(self, probe: Probe) -> ActionRequest:
            return ActionRequest("restart_container", {"container": "web; rm -rf /"})

    agent, docker = build([BROKEN], Policy(max_polls=1, cooldown_seconds=0), Rogue())
    report(agent.run(), docker)

    banner("4. Dry run: report everything, change nothing")
    print("  Worth leaving an agent in this mode for a week before it touches")
    print("  anything that matters.\n")
    agent, docker = build(
        [BROKEN], Policy(max_polls=2, max_attempts=2, cooldown_seconds=0, dry_run=True)
    )
    report(agent.run(), docker)

    banner("What the agent is allowed to do")
    from agent.actions import ACTIONS, action_names

    for name in action_names():
        action = ACTIONS[name]
        params = ", ".join(
            f"{key}={{{'|'.join(sorted(allowed))}}}" for key, allowed in action.params.items()
        )
        print(f"  {name:<20} {params or '-'}")
    print("\n  A model picks a name from that list. It cannot supply a command.")
    print("\nDone. Nothing above touched Docker or a network.\n")


if __name__ == "__main__":
    main()
