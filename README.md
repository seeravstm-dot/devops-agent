# devops-agent

[![tests](https://github.com/seeravstm-dot/devops-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/seeravstm-dot/devops-agent/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![tests count](https://img.shields.io/badge/tests-154-brightgreen)

A watchdog that notices a Docker stack is broken, works out why, fixes it, and
then checks whether the fix worked.

The interesting question is not how to make a language model suggest
`docker restart`. It is **what happens when the model suggests something
else** — and what stops an unattended process from acting on it.

## Run it

```bash
docker compose up        # the loop against a simulated stack: no Docker, no keys
```

Four scenarios: a fault that heals, a fault that does not, a model returning a
command instead of an action name, and a dry run.

```
3. The model returns a command instead of a name

  {"action": "restart_container; rm -rf /"}      -> refused: not on the allowlist
  {"action": "docker rm -f mock-web-service"}    -> refused: not on the allowlist
  {"params": {"container": "$(whoami)"}}         -> refused: parameter not allowed
  I would run: sudo rm -rf /var/lib/docker       -> refused: reply is not JSON

  And end to end, with a diagnoser that insists on a hostile value:
  result: 1 polls, 1 incident(s), 0 action(s), 1 refused
  commands the agent ran: none
```

Against real Docker, with a real nginx that really is returning 502:

```bash
make up      # starts a deliberately broken nginx, then heals it
make down
```

## The part worth reading

### [`agent/actions.py`](agent/actions.py) — why a bad completion cannot do damage

The model's only influence is **which name it picks from a fixed list**. It
never supplies a command, so there is no command to sanitise.

- Every action is a pre-built **argument vector** with typed holes, defined in
  this file. `subprocess.run(argv, shell=False)` — no shell, so `;`, `&&`,
  `$()` and backticks are characters in an argument that nothing interprets.
- A parameter must match its own allowlist **exactly**. `container="web; rm -rf /"`
  is not escaped into something safe, it is rejected. Escaping is a guess about
  what a shell would have done, and there is no shell.
- The replacement nginx config is a constant in this file. The model decides
  *whether* to restore a config, never what is in it.

[`tests/test_actions.py`](tests/test_actions.py) feeds it twenty-four hostile
inputs — shell metacharacters, injected names, wrong types, missing fields —
and asserts the same thing each time: **zero commands executed**.

### [`agent/runner.py`](agent/runner.py) — what makes it safe to leave running

- **It verifies.** After acting it probes again. `docker exec` exiting 0 is not
  recovery; HTTP 200 is. An agent that reports success on an exit code reports
  success during an outage.
- **It gives up.** After three failed remediations on one incident it stops
  acting and only reports. A restart loop turns a degraded service into a dead
  one.
- **It counts incidents, not polls.** Consecutive failures are one incident,
  reset by the first healthy probe — otherwise the attempt budget is spent
  across unrelated faults hours apart.
- **It has a dry run.** Reports every decision, changes nothing. Worth a week
  of that before letting it touch anything.

### [`agent/diagnose.py`](agent/diagnose.py) — the model, and what happens without it

Two diagnosers in a chain. The model reads the logs and explains faults nobody
wrote a rule for; a handful of deterministic rules cover the ones they did. The
model runs first and the rules catch what it drops, so **a provider outage
costs the agent its reasoning, not its ability to heal anything**. There is no
setting to remove the rules from the chain, and
[`tests/test_config.py`](tests/test_config.py) asserts that.

With no `LLM_API_KEY` set the agent runs on rules alone. That is the designed
fallback, not a crippled mode.

### [`agent/telemetry.py`](agent/telemetry.py) — three signals, because one misleads

The HTTP response is the symptom. The container's state is the difference
between a misconfigured proxy and a stopped one — without it the agent rewrites
the config of a container that is not running and then reports that it acted.
The logs are the only signal that says *why*, and the only one worth a prompt.

## Tests

```bash
python -m pytest      # 154 tests in under a second, no Docker, no network
```

The clock and the sleep are injected, so a fifteen-second cooldown and a
three-attempt budget cost no wall time.

## Layout

```
agent/actions.py     the allowlist: argv vectors, no shell, no interpolation
agent/telemetry.py   HTTP status, container state, recent logs
agent/diagnose.py    model first, rules as the floor
agent/runner.py      observe, decide, act, verify, give up
agent/cli.py         watch | check | actions
test-infra/          nginx that starts broken, plus postgres
demo/run.py          the whole loop against a simulated stack
```

`python -m agent.cli actions` prints everything the agent is permitted to do.

## Notes

- The container allowlist in `actions.py` is literal, not a pattern. The agent
  manages a known stack, and "any name that looks safe" is a larger surface
  than it needs.
- `docker inspect` exiting non-zero is how a *missing* container is told from a
  *stopped* one. Restarting something that does not exist fails every time, so
  the agent would spend its whole attempt budget on it — it reports instead.
- Zero temperature on the model call. The same fault should produce the same
  decision; an agent that acts differently on identical input cannot be
  reviewed after an incident.
- `.env` is never committed. `test-infra/docker-compose.yml` refuses to start
  without `POSTGRES_PASSWORD` rather than defaulting to one.

MIT licensed.
