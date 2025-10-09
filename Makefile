.PHONY: help install dev-install test serve ingest clean lint format docker-build docker-up docker-down docker-logs docker-dev

help:
	@echo "DSPy RAG+Extract - Available Commands:"
	@echo ""
	@echo "Local Development:"
	@echo "  make install      - Install production dependencies"
	@echo "  make dev-install  - Install dev dependencies"
	@echo "  make test         - Run test suite"
	@echo "  make serve        - Start FastAPI server"
	@echo "  make ingest       - Ingest sample PDFs (requires PDFs in data/)"
	@echo "  make clean        - Clean cache and temp files"
	@echo "  make lint         - Run mypy type checking"
	@echo "  make format       - Format code (if black installed)"
	@echo ""
	@echo "Docker Commands:"
	@echo "  make docker-build   - Build Docker image"
	@echo "  make docker-up      - Start services with Docker Compose"
	@echo "  make docker-down    - Stop Docker services"
	@echo "  make docker-logs    - View Docker logs"
	@echo "  make docker-dev     - Start development mode with hot reload"
	@echo "  make docker-prod    - Start production mode with Nginx"
	@echo "  make docker-mlflow  - Start with MLFlow experiment tracking"
	@echo "  make docker-full    - Start all services (API, Nginx, Redis, Monitoring, MLFlow)"
	@echo "  make docker-clean   - Stop and remove all containers and volumes"
	@echo ""

install:
	@echo "Installing production dependencies..."
	uv add dspy-ai fastapi uvicorn[standard] numpy faiss-cpu sentence-transformers \
	       pymupdf pdfplumber camelot-py[cv] opencv-python-headless pytesseract pillow pydantic

dev-install: install
	@echo "Installing dev dependencies..."
	uv add --group dev pytest mypy

test:
	@echo "Running tests..."
	uv run pytest tests/ -v

serve:
	@echo "Starting FastAPI server..."
	uv run uvicorn app:app --reload --port 8000

ingest:
	@echo "Ingesting PDFs from data/ directory..."
	@if [ -z "$$(ls -A data/*.pdf 2>/dev/null)" ]; then \
		echo "Error: No PDF files found in data/ directory"; \
		echo "Please add PDF files to data/ and try again"; \
		exit 1; \
	fi
	@echo "Found PDFs:"
	@ls -1 data/*.pdf
	@echo ""
	@echo "To ingest, run:"
	@echo 'curl -X POST http://localhost:8000/ingest -H "Content-Type: application/json" -d '"'"'{"paths": ["data/sample.pdf"]}'"'"''

clean:
	@echo "Cleaning cache and temp files..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	@echo "Clean complete"

lint:
	@echo "Running mypy type checking..."
	uv run mypy . --ignore-missing-imports || true

format:
	@echo "Formatting code..."
	@if command -v black >/dev/null 2>&1; then \
		black .; \
	else \
		echo "black not installed. Install with: uv add --group dev black"; \
	fi

# Quick start commands
.PHONY: quickstart
quickstart: dev-install
	@echo ""
	@echo "✓ Installation complete!"
	@echo ""
	@echo "Next steps:"
	@echo "1. Copy .env.example to .env and add your OPENAI_API_KEY"
	@echo "2. Place PDF files in the data/ directory"
	@echo "3. Run 'make serve' to start the server"
	@echo "4. Use the API endpoints to ingest and query documents"
	@echo ""
	@echo "See README.md for detailed usage instructions"

# Docker commands
docker-build:
	@echo "Building Docker image..."
	docker-compose build

docker-up:
	@echo "Starting Docker services..."
	@if [ ! -f .env ]; then \
		echo "⚠️  Warning: .env file not found. Copying from .env.docker..."; \
		cp .env.example .env; \
		echo "⚠️  Please edit .env and add your OPENAI_API_KEY"; \
		exit 1; \
	fi
	docker-compose up -d
	@echo ""
	@echo "✓ Services started!"
	@echo "API: http://localhost:8000"
	@echo "Docs: http://localhost:8000/docs"
	@echo ""
	@echo "View logs: make docker-logs"

docker-down:
	@echo "Stopping Docker services..."
	docker-compose down

docker-logs:
	@echo "Viewing Docker logs (Ctrl+C to exit)..."
	docker-compose logs -f

docker-dev:
	@echo "Starting development mode with hot reload..."
	@if [ ! -f .env ]; then \
		echo "⚠️  Warning: .env file not found. Copying from .env.docker..."; \
		cp .env.example .env; \
		echo "⚠️  Please edit .env and add your OPENAI_API_KEY"; \
		exit 1; \
	fi
	docker-compose -f docker-compose.dev.yaml up

docker-prod:
	@echo "Starting production mode with Nginx..."
	@if [ ! -f .env ]; then \
		echo "⚠️  Warning: .env file not found. Copying from .env.docker..."; \
		cp .env.example .env; \
		echo "⚠️  Please edit .env and add your OPENAI_API_KEY"; \
		exit 1; \
	fi
	docker-compose --profile production up -d
	@echo ""
	@echo "✓ Production services started!"
	@echo "API (via Nginx): http://localhost"
	@echo "API (direct): http://localhost:8000"
	@echo "Docs: http://localhost:8000/docs"

docker-mlflow:
	@echo "Starting services with MLFlow tracking..."
	@if [ ! -f .env ]; then \
		echo "⚠️  Warning: .env file not found. Copying from .env.docker..."; \
		cp .env.example .env; \
		echo "⚠️  Please edit .env and add your OPENAI_API_KEY"; \
		exit 1; \
	fi
	docker-compose --profile mlflow up -d
	@echo ""
	@echo "✓ Services started with MLFlow!"
	@echo "API: http://localhost:8000"
	@echo "MLFlow UI: http://localhost:5000"
	@echo ""
	@echo "Enable tracking by setting in .env:"
	@echo "MLFLOW_ENABLE_TRACKING=true"

docker-full:
	@echo "Starting all services (API + Nginx + Redis + Monitoring + MLFlow)..."
	@if [ ! -f .env ]; then \
		echo "⚠️  Warning: .env file not found. Copying from .env.docker..."; \
		cp .env.example .env; \
		echo "⚠️  Please edit .env and add your OPENAI_API_KEY"; \
		exit 1; \
	fi
	docker-compose --profile production --profile with-cache --profile monitoring --profile mlflow up -d
	@echo ""
	@echo "✓ All services started!"
	@echo "API: http://localhost:8000"
	@echo "Nginx: http://localhost"
	@echo "Prometheus: http://localhost:9090"
	@echo "Grafana: http://localhost:3000 (admin/admin)"
	@echo "MLFlow: http://localhost:5000"

docker-clean:
	@echo "Stopping and removing all containers, networks, and volumes..."
	docker-compose --profile production --profile with-cache --profile monitoring --profile mlflow down -v
	@echo "✓ Cleanup complete!"

docker-restart:
	@echo "Restarting Docker services..."
	docker-compose restart

docker-rebuild:
	@echo "Rebuilding and restarting services..."
	docker-compose down
	docker-compose build --no-cache
	docker-compose up -d
	@echo "✓ Services rebuilt and restarted!"