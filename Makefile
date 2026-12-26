.PHONY: help env build config up down logs ps train test test-parity test-load inject-drift lint clean

IMAGE ?= fraud-engine:py311
COMPOSE ?= docker compose
DOCKER_USER ?= --user "$$(id -u):$$(id -g)"
DOCKER_RUN = docker run --rm $(DOCKER_USER) -v "$(CURDIR):/app" -w /app -e PYTHONPATH=/app $(IMAGE)

help:
	@echo "Real-Time Fraud Detection & Drift Monitoring Engine"
	@echo "  make env          Create .env from .env.example if missing"
	@echo "  make build        Build shared Python 3.11 Docker image ($(IMAGE))"
	@echo "  make config       Validate docker-compose.yml syntax"
	@echo "  make up           Build and launch FastAPI, Redis, Postgres, Drift Worker, Prometheus, Grafana"
	@echo "  make down         Stop and remove containers"
	@echo "  make logs         Tail container logs"
	@echo "  make train        Run chronological training & calibration inside $(IMAGE) (persists to ./artifacts)"
	@echo "  make test         Run full pytest verification suite inside $(IMAGE)"
	@echo "  make test-parity  Run offline vs. online feature parity tests inside $(IMAGE)"
	@echo "  make test-load    Run load test verifying sub-50ms p99 latency inside $(IMAGE)"
	@echo "  make inject-drift Inject covariate-shifted traffic and trigger PSI > 0.25 drift alert"
	@echo "  make lint         Run ruff static analysis inside $(IMAGE)"

env:
	@test -f .env || (cp .env.example .env && echo "Created .env from .env.example")

build:
	docker build -t $(IMAGE) .

config:
	$(COMPOSE) --env-file $(if $(wildcard .env),.env,.env.example) config --quiet && echo "docker-compose.yml is valid"

up: env
	$(COMPOSE) up --build -d

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f --tail=100

ps:
	$(COMPOSE) ps

train:
	$(DOCKER_RUN) python -m src.models.train

test:
	$(DOCKER_RUN) pytest -v

test-parity:
	$(DOCKER_RUN) pytest tests/test_feature_parity.py -v

test-load:
	docker run --rm $(DOCKER_USER) --add-host=host.docker.internal:host-gateway -v "$(CURDIR):/app" -w /app -e PYTHONPATH=/app $(IMAGE) python scripts/load_test.py --url http://host.docker.internal:8000/score

inject-drift:
	docker run --rm $(DOCKER_USER) --add-host=host.docker.internal:host-gateway -v "$(CURDIR):/app" -w /app -e PYTHONPATH=/app $(IMAGE) python scripts/simulate_drift.py --url http://host.docker.internal:8000/score

lint:
	$(DOCKER_RUN) ruff check src tests scripts

clean:
	$(COMPOSE) down -v
