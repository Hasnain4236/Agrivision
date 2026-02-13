# ============================================
# AgriVision - Makefile
# Quick commands for development & deployment
# ============================================

.PHONY: help install test lint run clean docker docs prepare train

# Default
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ---- Setup ----
install: ## Install all dependencies
	python3 -m venv venv
	./venv/bin/pip install --upgrade pip
	./venv/bin/pip install -r requirements.txt
	@echo "✅ Dependencies installed. Activate with: source venv/bin/activate"

# ---- Development ----
run: ## Start the API server (development mode)
	./venv/bin/uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

test: ## Run all tests
	./venv/bin/python -m pytest tests/ -v --tb=short

test-cov: ## Run tests with coverage report
	./venv/bin/python -m pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

test-quick: ## Run tests (fast, no verbose)
	./venv/bin/python -m pytest tests/ -q

lint: ## Run linter
	./venv/bin/ruff check src/ tests/

format: ## Auto-format code
	./venv/bin/ruff format src/ tests/

# ---- ML Pipeline ----
download-data: ## Download training datasets
	./venv/bin/python scripts/download_datasets.py --all

prepare: ## Prepare training data
	./venv/bin/python src/01_prepare_data.py

train: ## Train the YOLO model
	./venv/bin/python src/02_train_model.py

train-quick: ## Quick training (10 epochs) for testing
	./venv/bin/python src/02_train_model.py --epochs 10 --batch 8

export: ## Export model to TFLite
	./venv/bin/python src/02_train_model.py --export-only

# ---- Soil Engine ----
soil: ## Query soil data (usage: make soil LAT=30.15 LON=71.52)
	./venv/bin/python src/03_geo_engine.py --lat $(LAT) --lon $(LON)

soil-json: ## Query soil data as JSON
	./venv/bin/python src/03_geo_engine.py --lat $(LAT) --lon $(LON) --json

# ---- Docker ----
docker-build: ## Build Docker image
	docker build -t agrivision:latest .

docker-run: ## Run with Docker
	docker run -p 8000:8000 --name agrivision agrivision:latest

docker-up: ## Start full stack with Docker Compose
	docker compose up -d

docker-down: ## Stop Docker Compose
	docker compose down

# ---- Cleanup ----
clean: ## Remove build artifacts and caches
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf htmlcov/ .coverage logs/*.log
	@echo "✅ Cleaned up."

clean-all: clean ## Remove everything including venv and data
	rm -rf venv/ data/processed/images/ data/processed/labels/ models/runs/
	@echo "✅ Full clean complete."
