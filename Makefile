# Agentic RAG — Makefile
# Usage: make <target>

.PHONY: help up down build logs test health ingest-sample clean

## Show this help
help:
	@grep -E '^##' Makefile | sed 's/## //'
	@echo ""
	@grep -E '^[a-z-]+:' Makefile | sed 's/:.*/ /' | xargs -I{} echo "  make {}"

## Start all services (first run)
up:
	docker compose up --build -d
	@echo ""
	@echo "Services starting..."
	@echo "  OpenWebUI:   http://localhost:3000"
	@echo "  API Docs:    http://localhost:8000/docs"
	@echo "  Phoenix UI:  http://localhost:6006"
	@echo ""
	@echo "Run 'make health' to check service status"

## Stop all services
down:
	docker compose down

## Rebuild the backend image
build:
	docker compose build backend

## Follow backend logs
logs:
	docker compose logs -f backend

## Check health of all services
health:
	curl -s http://localhost:8000/api/health | python -m json.tool

## Run tests inside the backend container
test:
	docker compose exec backend pytest tests/ -v

## Download and ingest sample PDFs
ingest-sample:
	python scripts/download_samples.py
	@echo "Ingesting downloaded samples..."
	@for f in data/uploads/*.pdf; do \
		echo "Ingesting: $$f"; \
		curl -X POST http://localhost:8000/api/ingest -F "file=@$$f" -s | python -m json.tool; \
	done

## Tail all service logs
logs-all:
	docker compose logs -f

## Stop and remove all volumes (full reset)
clean:
	docker compose down -v --remove-orphans
	@echo "All data volumes removed. Run 'make up' for a fresh start."

## Open the chat UI in browser
open:
	start http://localhost:3000

## Open Phoenix tracing UI in browser
open-phoenix:
	start http://localhost:6006

## Open Swagger API docs in browser
open-docs:
	start http://localhost:8000/docs
