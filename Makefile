IMAGE_NAME ?= splinterhead27/syncmp
IMAGE_TAG ?= develop
GPU_BACKEND ?= cpu
PLATFORMS ?= linux/arm64,linux/amd64
GPU_PLATFORMS ?= linux/amd64
CONTAINER_NAME ?= syncmp
REDIS_CONTAINER ?= syncmp-redis
PORT ?= 8000
DATA_DIR ?= $(PWD)/data/uploads

.PHONY: help stack-up stack-down stack-logs monitor-up monitor-down redis-up redis-down hybrid hybrid-down worker docker-build docker-build-gpu docker-push docker-push-gpu docker-run docker-stop docker-logs docker-status dev test backend frontend build clean

help: ## Show this help message
	@echo "SyncMP - Development & Container Commands"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

# --- Containerized Stack (Isolated Networks) ---
stack-up: ## Start core stack (API on :8000, Worker, Redis isolated on internal backend-net)
	@mkdir -p data/uploads data/processing data/hls data/thumbnails
	docker compose up -d --build
	@echo "\nCore stack running:"
	@echo "  • Web UI & API (Ingress): http://localhost:8000"
	@echo "  • Redis & Worker:        Isolated on internal 'backend-net' (no host ports exposed)"

stack-down: ## Stop and tear down all compose containers and networks
	docker compose --profile monitoring down

stack-logs: ## Follow logs across running containers
	docker compose logs -f

monitor-up: ## Start optional monitoring dashboards (Flower & Redis Commander on 127.0.0.1)
	docker compose --profile monitoring up -d flower redis-commander
	@echo "\nMonitoring tools running on loopback:"
	@echo "  • Celery Flower:     http://localhost:5555"
	@echo "  • Redis Commander:   http://localhost:8081"

monitor-down: ## Stop optional monitoring dashboard containers
	docker compose stop flower redis-commander
	docker compose rm -f flower redis-commander

# --- Standalone Host Development ---
redis-up: ## Run standalone Redis with host port :6379 for host-based development
	@docker rm -f $(REDIS_CONTAINER) 2>/dev/null || true
	docker run -d --name $(REDIS_CONTAINER) -p 6379:6379 redis:7-alpine
	@echo "Local Redis broker running at redis://localhost:6379/0"

redis-down: ## Stop standalone Redis broker container
	@docker stop $(REDIS_CONTAINER) 2>/dev/null || true
	@docker rm $(REDIS_CONTAINER) 2>/dev/null || true
	@echo "Local Redis broker stopped."

redis-clean:
	@docker volume rm -f redis-data

hybrid: ## Run Redis in Docker + native Apple Silicon host stack (API, UI, Celery worker w/ VideoToolbox)
	@mkdir -p data/uploads data/processing data/hls data/thumbnails
	@docker compose --profile monitoring down 2>/dev/null || true
	@$(MAKE) redis-up
	@echo "Waiting for Redis broker..."
	@until docker exec $(REDIS_CONTAINER) redis-cli ping >/dev/null 2>&1; do sleep 0.2; done
	@trap 'docker stop $(REDIS_CONTAINER) >/dev/null 2>&1 || true; docker rm $(REDIS_CONTAINER) >/dev/null 2>&1 || true' EXIT INT TERM; $(if $(wildcard .venv/bin/python3),.venv/bin/python3,python3) scripts/run_local.py --with-worker

hybrid-down: ## Stop the Dockerized Redis broker started by hybrid mode
	@docker compose --profile monitoring down 2>/dev/null || true
	@$(MAKE) redis-down

worker: ## Run local Celery GPU pipeline worker on host (sequential concurrency=1)
	PYTHONPATH=. .venv/bin/celery -A backend.celery_app.celery_app worker --loglevel=INFO --concurrency=1 -P solo

dev: ## Run local backend (FastAPI) and frontend (React/Vite) concurrently on host
	python3 scripts/run_local.py

backend: ## Run only local FastAPI backend with auto-reload
	PYTHONPATH=. .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

frontend: ## Run only local Vite React dev server
	cd frontend && npm run dev

test: ## Run backend unit and integration tests with pytest
	PYTHONPATH=. .venv/bin/pytest tests/ -v

build: ## Build frontend production assets locally
	cd frontend && npm run build

# --- Single Container Deployment ---
docker-build: ## Build deployment container (GPU_BACKEND=cpu by default; use docker-build-gpu for CUDA)
	docker build --build-arg GPU_BACKEND=$(GPU_BACKEND) -t $(IMAGE_NAME):$(IMAGE_TAG) .

docker-build-gpu: ## Build NVIDIA CUDA + NVENC container for linux/amd64
	docker buildx build \
		--platform $(GPU_PLATFORMS) \
		--build-arg GPU_BACKEND=cuda \
		-t $(IMAGE_NAME):gpu-$(IMAGE_TAG) \
		--load \
		.

docker-push: ## Build and push images (CPU multi-arch by default; use docker-push-gpu for CUDA/NVENC)
	docker buildx build \
		--platform $(PLATFORMS) \
		--build-arg GPU_BACKEND=$(GPU_BACKEND) \
		-t $(IMAGE_NAME):$(IMAGE_TAG) \
		--push \
		.

docker-push-gpu: ## Build NVIDIA CUDA + NVENC image (linux/amd64) and push to registry
	docker buildx build \
		--platform $(GPU_PLATFORMS) \
		--build-arg GPU_BACKEND=cuda \
		-t $(IMAGE_NAME):gpu-$(IMAGE_TAG) \
		--push \
		.

docker-run: ## Run single container deployment on port 8000 with volume-mounted storage
	@mkdir -p $(DATA_DIR)
	@docker rm -f $(CONTAINER_NAME) 2>/dev/null || true
	docker run -d \
		--name $(CONTAINER_NAME) \
		-p $(PORT):8000 \
		-v $(DATA_DIR):/app/data/uploads \
		--restart unless-stopped \
		$(IMAGE_NAME):$(IMAGE_TAG)
	@echo "\nContainer '$(CONTAINER_NAME)' is running at http://localhost:$(PORT)"
	@echo "Uploads storage mounted at: $(DATA_DIR)"

docker-stop: ## Stop and remove the single deployment container
	@docker stop $(CONTAINER_NAME) 2>/dev/null || true
	@docker rm $(CONTAINER_NAME) 2>/dev/null || true
	@echo "Container '$(CONTAINER_NAME)' stopped and removed."

docker-logs: ## Tail logs from the single deployment container
	docker logs -f $(CONTAINER_NAME)

docker-status: ## Check container status and health
	docker ps -a --filter name=$(CONTAINER_NAME)

clean: ## Clean local build artifacts and cache
	rm -rf frontend/dist .pytest_cache

data-clean: ## Wipe local data directories (uploads, processing artifacts, thumbnails, and HLS segments)
	rm -rf data/*
	sleep 3
