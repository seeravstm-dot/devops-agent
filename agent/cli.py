"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
import signal
import sys

from .actions import ACTIONS, SubprocessRunner, action_names
from .config import Settings, build_diagnoser
from .runner import Agent
from .telemetry import HealthProbe


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="agent", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    watch = sub.add_parser("watch", help="poll the stack and heal it")
    watch.add_argument("--url", default=None)
    watch.add_argument("--container", default=None)
    watch.add_argument("--poll", type=float, default=None, help="seconds between polls")
    watch.add_argument("--max-polls", type=int, default=None)
    watch.add_argument("--max-attempts", type=int, default=None)
    watch.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would be done and change nothing",
    )
    watch.add_argument("--verbose", action="store_true")

    sub.add_parser("check", help="probe once and print what it sees")
    sub.add_parser("actions", help="list the actions the agent is allowed to take")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "actions":
        return _print_actions()

    settings = Settings.load()
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else settings.log_level,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    runner = SubprocessRunner()
    url = getattr(args, "url", None) or settings.target_url
    container = getattr(args, "container", None) or settings.target_container
    probe = HealthProbe(url, container, runner)

    if args.command == "check":
        sample = probe.sample()
        print(sample.summary)
        print(sample.as_prompt_json())
        return 0 if sample.healthy else 1

    policy = settings.policy()
    if args.poll is not None:
        policy = _replace(policy, poll_seconds=args.poll)
    if args.max_polls is not None:
        policy = _replace(policy, max_polls=args.max_polls)
    if args.max_attempts is not None:
        policy = _replace(policy, max_attempts=args.max_attempts)
    if args.dry_run:
        policy = _replace(policy, dry_run=True)

    diagnoser = build_diagnoser(settings)
    logging.info(
        "diagnosers: %s",
        ", ".join(d.name for d in getattr(diagnoser, "diagnosers", [diagnoser])),
    )

    agent = Agent(probe, diagnoser, runner, policy)
    _install_signal_handlers(agent)

    state = agent.run()
    print(state)
    # Non-zero when something was left broken, so a supervisor or a CI job
    # can tell "ran and healed" from "ran and gave up".
    return 1 if state.gave_up or (state.current is not None) else 0


def _print_actions() -> int:
    print("The agent can take exactly these actions, and nothing else:\n")
    for name in action_names():
        action = ACTIONS[name]
        print(f"  {name}")
        print(f"      {action.description}")
        if action.params:
            for key, allowed in action.params.items():
                print(f"      {key}: {', '.join(sorted(allowed))}")
        print()
    print("A model chooses a name from this list. It cannot supply a command.")
    return 0


def _replace(policy, **changes):
    from dataclasses import replace

    return replace(policy, **changes)


def _install_signal_handlers(agent: Agent) -> None:
    """Finish the current cycle, then stop - rather than dying mid-remediation."""
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: agent.stop())


if __name__ == "__main__":
    sys.exit(main())
