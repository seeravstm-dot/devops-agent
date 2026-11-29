.PHONY: install test lint demo check up down clean

install:
	python -m pip install -r requirements-dev.txt

test:
	python -m pytest

lint:
	python -m ruff check .

# The whole loop against a simulated stack. No Docker, no network, no keys.
demo:
	python -m demo.run

# What the agent is allowed to do, and nothing else.
actions:
	python -m agent.cli actions

# The real thing: a broken nginx in Docker, healed for real.
up:
	docker compose -f test-infra/docker-compose.yml up -d
	python -m agent.cli watch --max-polls 6 --poll 3

down:
	docker compose -f test-infra/docker-compose.yml down -v

check:
	python -m agent.cli check

clean:
	rm -rf .pytest_cache .ruff_cache
