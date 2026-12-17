.DEFAULT_GOAL := help
COMPOSE := docker compose

help: ## Show the available commands
	@grep -E "^[a-zA-Z_-]+:.*?## " $(MAKEFILE_LIST) | awk "BEGIN {FS = \":.*?## \"}; {printf \"  %-14s %s\\n\", \$$1, \$$2}"

up: ## Start everything (mongo, redis, ollama, backend, ui)
	$(COMPOSE) up --build

down: ## Stop everything, keep data
	$(COMPOSE) down

clean: ## Stop everything and delete volumes (index, models, conversations)
	$(COMPOSE) down -v

logs: ## Follow the backend log
	$(COMPOSE) logs -f backend

ps: ## Show service status
	$(COMPOSE) ps

test: ## Run the backend test suite in a throwaway container
	$(COMPOSE) run --rm --entrypoint sh backend -c "pip install -q -r requirements-dev.txt && python -m pytest -q"

eval: ## Run the eval harness against the running stack
	$(COMPOSE) exec backend python scripts/eval.py --api http://localhost:8000

eval-offline: ## Run the eval harness with no infrastructure at all
	cd backend && pip install -q -r requirements-dev.txt && cd .. && python scripts/eval.py --offline

samples: ## Regenerate the sample media with ffmpeg
	python3 scripts/make_samples.py

ingest: ## Re-index the media folder
	curl -fsS -X POST http://localhost:8000/api/ingest && echo

.PHONY: help up down clean logs ps test eval eval-offline samples ingest
