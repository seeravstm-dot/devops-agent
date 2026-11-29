FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY agent/ ./agent/
COPY demo/ ./demo/
COPY pyproject.toml .

# The simulated run needs nothing from the host. Watching a real stack needs
# the Docker socket mounted - see docker-compose.yml, where that is commented
# out rather than enabled by default, because handing a container the Docker
# socket is handing it the host.
CMD ["python", "-m", "demo.run"]
