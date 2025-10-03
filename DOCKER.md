# Docker Deployment Guide

Complete guide to running the DSPy RAG+Extract system using Docker and Docker Compose.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Docker Compose Profiles](#docker-compose-profiles)
3. [Configuration](#configuration)
4. [Development Setup](#development-setup)
5. [Production Deployment](#production-deployment)
6. [Service Management](#service-management)
7. [Troubleshooting](#troubleshooting)

---

## Quick Start

### Prerequisites

- Docker Engine 20.10+ or Docker Desktop
- Docker Compose V2
- At least 4GB of available RAM
- OpenAI API key

### Basic Setup

1. **Clone and navigate to project:**
   ```bash
   cd /path/to/dspy_ragx
   ```

2. **Create environment file:**
   ```bash
   cp .env.docker .env
   # Edit .env and add your OPENAI_API_KEY
   ```

3. **Build and start services:**
   ```bash
   docker-compose up --build
   ```

4. **Verify the service is running:**
   ```bash
   curl http://localhost:8000/
   ```

5. **Access the API documentation:**
   - Swagger UI: http://localhost:8000/docs
   - ReDoc: http://localhost:8000/redoc

### Quick Test

```bash
# Place a PDF in the data directory
cp /path/to/sample.pdf data/

# Ingest the PDF
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"paths": ["data/sample.pdf"]}'

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?", "k": 6}'
```

---

## Docker Compose Profiles

The docker-compose.yaml includes different profiles for different use cases:

### Default Profile (API Only)

Just the core API service:

```bash
docker-compose up -d
```

**Services included:**
- `dspy-ragx-api`: Main FastAPI application

### Production Profile (with Nginx)

API with Nginx reverse proxy:

```bash
docker-compose --profile production up -d
```

**Services included:**
- `dspy-ragx-api`: Main FastAPI application
- `nginx`: Reverse proxy with rate limiting

**Access:**
- API via Nginx: http://localhost/ (port 80)
- Direct API: http://localhost:8000/

### With Cache Profile (Redis)

API with Redis caching (for future optimization):

```bash
docker-compose --profile with-cache up -d
```

**Services included:**
- `dspy-ragx-api`: Main FastAPI application
- `redis`: Redis cache server

### Monitoring Profile

Full monitoring stack with Prometheus and Grafana:

```bash
docker-compose --profile monitoring up -d
```

**Services included:**
- `dspy-ragx-api`: Main FastAPI application
- `prometheus`: Metrics collection
- `grafana`: Metrics visualization

**Access:**
- Prometheus: http://localhost:9090/
- Grafana: http://localhost:3000/ (default: admin/admin)

### MLFlow Profile

Experiment tracking and model versioning:

```bash
docker-compose --profile mlflow up -d

# Or with make
make docker-mlflow
```

**Services included:**
- `dspy-ragx-api`: Main FastAPI application
- `mlflow-server`: MLFlow tracking server
- `mlflow-db`: PostgreSQL for metadata

**Access:**
- MLFlow UI: http://localhost:5000/

**Enable tracking in .env:**
```bash
MLFLOW_ENABLE_TRACKING=true
MLFLOW_TRACKING_URI=http://mlflow-server:5000
```

See [MLFLOW.md](MLFLOW.md) for complete MLFlow documentation.

### All Profiles Combined

Run everything:

```bash
docker-compose --profile production --profile with-cache --profile monitoring --profile mlflow up -d

# Or with make
make docker-full
```

---

## Configuration

### Environment Variables

Create a `.env` file from the template:

```bash
cp .env.docker .env
```

**Required variables:**

```bash
# OpenAI API Key (REQUIRED)
OPENAI_API_KEY=sk-your-actual-key-here
```

**Optional variables:**

```bash
# Anthropic API Key (for Claude models)
ANTHROPIC_API_KEY=sk-ant-your-key-here

# Grafana admin password
GRAFANA_PASSWORD=secure-password-here

# Application overrides
DEFAULT_LM=openai/gpt-4o-mini
REACT_MAX_ITERS=10
DEFAULT_TOP_K=6
RETRY_TOP_K=12
OCR_DPI=300
```

### Volume Mounts

The compose file mounts these directories:

- `./data:/app/data` - PDF storage
- `./schemas:/app/schemas` - JSON schema definitions

### Port Mappings

Default ports:

- `8000` - FastAPI API
- `80` - Nginx (production profile)
- `443` - Nginx HTTPS (production profile, requires SSL setup)
- `6379` - Redis (with-cache profile)
- `9090` - Prometheus (monitoring profile)
- `3000` - Grafana (monitoring profile)

To change ports, edit `docker-compose.yaml`:

```yaml
ports:
  - "8080:8000"  # Change host port (left side)
```

---

## Development Setup

For development with hot reload:

### Using Development Compose

```bash
# Use the development compose file
docker-compose -f docker-compose.dev.yaml up

# Or with build
docker-compose -f docker-compose.dev.yaml up --build
```

**Features:**
- Hot reload on code changes
- Full project mounted as volume
- Logs visible in terminal

### Manual Development Setup

```bash
# Build the image
docker build -t dspy-ragx:dev .

# Run with volume mount
docker run -it --rm \
  -p 8000:8000 \
  -v $(pwd):/app \
  -e OPENAI_API_KEY=${OPENAI_API_KEY} \
  dspy-ragx:dev \
  uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### Debugging

Access container shell:

```bash
docker-compose exec dspy-ragx-api /bin/bash
```

View logs:

```bash
docker-compose logs -f dspy-ragx-api
```

---

## Production Deployment

### Basic Production Setup

1. **Configure environment:**
   ```bash
   cp .env.docker .env
   # Add production API keys and settings
   ```

2. **Start with production profile:**
   ```bash
   docker-compose --profile production up -d
   ```

3. **Verify health:**
   ```bash
   curl http://localhost/health
   ```

### With HTTPS (SSL)

1. **Generate or obtain SSL certificates:**
   ```bash
   mkdir -p ssl
   # Place your cert.pem and key.pem in ./ssl/
   ```

2. **Update nginx.conf to enable HTTPS section**

3. **Update docker-compose.yaml to mount SSL:**
   ```yaml
   nginx:
     volumes:
       - ./nginx.conf:/etc/nginx/nginx.conf:ro
       - ./ssl:/etc/nginx/ssl:ro  # Uncomment this line
   ```

4. **Restart services:**
   ```bash
   docker-compose --profile production down
   docker-compose --profile production up -d
   ```

### Resource Limits

Add resource limits to docker-compose.yaml:

```yaml
services:
  dspy-ragx-api:
    deploy:
      resources:
        limits:
          cpus: '2.0'
          memory: 4G
        reservations:
          cpus: '1.0'
          memory: 2G
```

### Automatic Restarts

All services are configured with `restart: unless-stopped` for automatic recovery.

To disable:

```yaml
restart: "no"
```

---

## Service Management

### Starting Services

```bash
# Start in background (detached)
docker-compose up -d

# Start with specific profile
docker-compose --profile production up -d

# Start and rebuild
docker-compose up -d --build
```

### Stopping Services

```bash
# Stop all services
docker-compose down

# Stop and remove volumes
docker-compose down -v

# Stop specific service
docker-compose stop dspy-ragx-api
```

### Viewing Logs

```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f dspy-ragx-api

# Last 100 lines
docker-compose logs --tail=100 dspy-ragx-api
```

### Scaling

Scale the API service (requires load balancer):

```bash
docker-compose up -d --scale dspy-ragx-api=3
```

### Health Checks

Check service health:

```bash
docker-compose ps
```

Manual health check:

```bash
curl http://localhost:8000/
```

### Updates and Rebuilds

```bash
# Pull latest changes
git pull

# Rebuild and restart
docker-compose down
docker-compose up -d --build

# Or rolling update
docker-compose up -d --build --no-deps dspy-ragx-api
```

---

## Troubleshooting

### Issue: Container won't start

**Check logs:**
```bash
docker-compose logs dspy-ragx-api
```

**Common causes:**
- Missing `OPENAI_API_KEY` in `.env`
- Port 8000 already in use
- Insufficient memory

**Solutions:**
```bash
# Check environment variables
docker-compose config

# Check port usage
lsof -i :8000

# Increase Docker memory (Docker Desktop)
# Settings > Resources > Memory > 4GB+
```

### Issue: "OPENAI_API_KEY not set"

**Solution:**
```bash
# Verify .env file exists
cat .env | grep OPENAI_API_KEY

# Restart with new environment
docker-compose down
docker-compose up -d
```

### Issue: Tesseract not found

**This should not happen in Docker, but to verify:**

```bash
docker-compose exec dspy-ragx-api tesseract --version
```

**If missing, rebuild:**
```bash
docker-compose down
docker-compose build --no-cache
docker-compose up -d
```

### Issue: Out of memory

**Symptoms:**
- Container crashes
- Killed processes

**Solutions:**

1. **Increase Docker memory:**
   - Docker Desktop: Settings > Resources > Memory
   - Linux: Edit `/etc/docker/daemon.json`

2. **Add memory limits:**
   ```yaml
   services:
     dspy-ragx-api:
       mem_limit: 4g
   ```

3. **Process fewer PDFs at once**

### Issue: Slow embedding generation

**Solutions:**

1. **Use GPU version:**
   
   Edit Dockerfile:
   ```dockerfile
   # Change faiss-cpu to faiss-gpu
   RUN uv pip install --system faiss-gpu
   ```
   
   Update docker-compose.yaml:
   ```yaml
   dspy-ragx-api:
     deploy:
       resources:
         reservations:
           devices:
             - driver: nvidia
               count: 1
               capabilities: [gpu]
   ```

2. **Reduce batch size in embed.py:**
   ```python
   batch_size=32  # Reduced from 64
   ```

### Issue: Cannot access from host

**Check container is running:**
```bash
docker-compose ps
```

**Check port binding:**
```bash
docker-compose port dspy-ragx-api 8000
```

**Test from within container:**
```bash
docker-compose exec dspy-ragx-api curl http://localhost:8000/
```

**Check firewall:**
```bash
# macOS
sudo pfctl -d  # Disable firewall temporarily

# Linux
sudo ufw allow 8000
```

### Issue: Volume mount not working

**Verify mount paths:**
```bash
docker-compose config | grep -A 5 volumes
```

**Check file permissions:**
```bash
ls -la data/
chmod 755 data/
```

**Test with absolute path:**
```yaml
volumes:
  - /absolute/path/to/data:/app/data
```

### Issue: Network errors between containers

**Check network:**
```bash
docker network ls
docker network inspect dspy_dspy-network
```

**Restart network:**
```bash
docker-compose down
docker network prune
docker-compose up -d
```

### Monitoring Container Resources

```bash
# Real-time stats
docker stats

# Specific container
docker stats dspy-ragx-api

# Check disk usage
docker system df
```

### Clean Up

```bash
# Remove stopped containers
docker-compose down

# Remove volumes
docker-compose down -v

# Clean up Docker system
docker system prune -a

# Remove specific volumes
docker volume rm dspy_ragx_redis-data
```

---

## Advanced Configuration

### Using Docker Secrets (Docker Swarm)

For production secrets management:

```yaml
services:
  dspy-ragx-api:
    secrets:
      - openai_api_key
    environment:
      - OPENAI_API_KEY_FILE=/run/secrets/openai_api_key

secrets:
  openai_api_key:
    file: ./secrets/openai_api_key.txt
```

### Multi-Stage Build Optimization

The Dockerfile uses a multi-stage build. To further optimize:

```dockerfile
# Add a builder stage
FROM python:3.11-slim as builder
# ... install and build ...

FROM python:3.11-slim
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
# ... rest of config ...
```

### Custom Networks

Create isolated networks:

```yaml
networks:
  frontend:
    driver: bridge
  backend:
    driver: bridge
    internal: true  # No external access

services:
  nginx:
    networks:
      - frontend
  dspy-ragx-api:
    networks:
      - frontend
      - backend
```

---

## Quick Reference

### Common Commands

```bash
# Start all services
docker-compose up -d

# Start with production profile
docker-compose --profile production up -d

# View logs
docker-compose logs -f

# Restart a service
docker-compose restart dspy-ragx-api

# Stop all services
docker-compose down

# Rebuild and restart
docker-compose up -d --build

# Execute command in container
docker-compose exec dspy-ragx-api bash

# Check health
curl http://localhost:8000/
```

### Service URLs

| Service | URL | Profile |
|---------|-----|---------|
| API | http://localhost:8000 | default |
| API Docs | http://localhost:8000/docs | default |
| Nginx | http://localhost | production |
| Redis | localhost:6379 | with-cache |
| Prometheus | http://localhost:9090 | monitoring |
| Grafana | http://localhost:3000 | monitoring |
| MLFlow | http://localhost:5000 | mlflow |
| MLFlow DB | localhost:5432 | mlflow |

---

## Next Steps

1. **Set up monitoring:** Use the monitoring profile to track performance
2. **Configure HTTPS:** Add SSL certificates for production
3. **Implement caching:** Use Redis profile for query caching
4. **Scale horizontally:** Deploy multiple API containers with load balancer
5. **CI/CD integration:** Automate builds and deployments

For more information, see the main [TUTORIAL.md](TUTORIAL.md) for application usage.

---

**Document Version**: 1.0  
**Last Updated**: October 2025
