SHELL := /bin/sh
.DEFAULT_GOAL := help

IMAGE        ?= aqp:dev
KIND_CLUSTER ?= aqp
NAMESPACE    ?= aqp
RELEASE      ?= aqp
CHART        := deploy/helm/aqp
COMPOSE      := docker compose --env-file .env -f deploy/compose/docker-compose.yml

.PHONY: help install lint typecheck test test-all check ui compose-up compose-down kind-up kind-down \
        helm-lint helm-sync-config helm-check-config docker-build demo

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

install: ## Install dev environment (all extras that CI needs)
	uv sync --extra data --extra api --extra agents --extra ui

lint: ## Ruff
	uv run ruff check src tests

typecheck: ## Mypy (strict)
	uv run mypy src

test: ## Offline tests (no network, no LLM)
	uv run pytest -m "not network and not llm"

test-all: ## Everything, including network/LLM tests
	uv run pytest

check: lint typecheck test ## lint + typecheck + test

docker-build: ## Build the image locally
	docker build -f deploy/docker/Dockerfile -t $(IMAGE) .

.env:
	cp .env.example .env
	@echo "Created .env from .env.example - edit the passwords before sharing the stack."

compose-up: .env ## Start the docker compose stack (add PROFILES="--profile observability")
	$(COMPOSE) $(PROFILES) up -d --build

compose-down: ## Stop the compose stack (volumes kept; add ARGS=-v to wipe)
	$(COMPOSE) --profile jobs --profile orchestration --profile tracking --profile observability down $(ARGS)

kind-up: docker-build ## Create a kind cluster, load the image, helm install with values-local
	@kind get clusters | grep -qx $(KIND_CLUSTER) || kind create cluster --name $(KIND_CLUSTER)
	kind load docker-image $(IMAGE) --name $(KIND_CLUSTER)
	helm upgrade --install $(RELEASE) $(CHART) -n $(NAMESPACE) --create-namespace \
		-f $(CHART)/values-local.yaml --set image.repository=$(word 1,$(subst :, ,$(IMAGE))) \
		--set image.tag=$(word 2,$(subst :, ,$(IMAGE)))
	@echo "Next: kubectl -n $(NAMESPACE) port-forward svc/$(RELEASE)-api 8000:80"

kind-down: ## Delete the kind cluster
	kind delete cluster --name $(KIND_CLUSTER)

helm-lint: helm-check-config ## helm lint + template for all values files
	helm lint $(CHART)
	helm lint $(CHART) -f $(CHART)/values-local.yaml
	helm lint $(CHART) -f $(CHART)/values-oci.yaml
	helm template $(RELEASE) $(CHART) -f $(CHART)/values-local.yaml >/dev/null
	helm template $(RELEASE) $(CHART) -f $(CHART)/values-oci.yaml >/dev/null

helm-sync-config: ## Copy config/*.yaml into the chart
	cp config/limits.yaml config/llm.yaml config/decisions.yaml $(CHART)/files/

helm-check-config: ## Fail if chart policy files drifted from config/
	@for f in limits llm decisions; do diff -q config/$$f.yaml $(CHART)/files/$$f.yaml || exit 1; done

ui: ## Read-only dashboard on http://127.0.0.1:8501
	uv run aqp ui

demo: ## End-to-end offline demo
	uv run aqp demo
