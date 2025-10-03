# 🚀 Quick Start with Docker

Get the DSPy RAG+Extract system running in under 5 minutes!

## Prerequisites

- Docker Desktop or Docker Engine 20.10+
- Docker Compose V2
- OpenAI API key

## 5-Minute Setup

### 1. Set up environment

```bash
# Copy environment template
cp .env.docker .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=sk-your-actual-key-here
```

### 2. Start the application

```bash
# Build and start services
make docker-up

# Or without Make
docker-compose up -d --build
```

### 3. Verify it's running

```bash
curl http://localhost:8000/
```

Expected response:
```json
{
  "status": "ok",
  "corpus_size": 0,
  "agent_ready": true
}
```

### 4. Try it out!

```bash
# Place a PDF in data directory
cp ~/Downloads/sample.pdf data/

# Ingest the PDF
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"paths": ["data/sample.pdf"]}'

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?", "k": 6}'
```

## Access Points

- **API**: http://localhost:8000
- **Interactive Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Common Commands

```bash
# View logs
make docker-logs
# or
docker-compose logs -f

# Stop services
make docker-down
# or
docker-compose down

# Restart services
make docker-restart
# or
docker-compose restart

# Stop and remove everything
make docker-clean
```

## Development Mode (Hot Reload)

For development with automatic code reloading:

```bash
make docker-dev
# or
docker-compose -f docker-compose.dev.yaml up
```

## Production Mode (with Nginx)

For production deployment with reverse proxy:

```bash
make docker-prod
# or
docker-compose --profile production up -d
```

Access via:
- Nginx: http://localhost (port 80)
- Direct API: http://localhost:8000

## Full Stack (Everything)

Start with monitoring and caching:

```bash
make docker-full
```

This starts:
- FastAPI API (port 8000)
- Nginx (port 80)
- Redis (port 6379)
- Prometheus (port 9090)
- Grafana (port 3000)

## Troubleshooting

### "Cannot connect to Docker daemon"

Make sure Docker Desktop is running:
```bash
docker ps
```

### "Port already in use"

Stop conflicting services:
```bash
# Check what's using port 8000
lsof -i :8000

# Or change the port in docker-compose.yaml
```

### "OPENAI_API_KEY not set"

Verify your `.env` file:
```bash
cat .env | grep OPENAI_API_KEY
```

### Container keeps restarting

Check logs:
```bash
docker-compose logs dspy-ragx-api
```

## Next Steps

- Read [DOCKER.md](DOCKER.md) for detailed Docker documentation
- Read [TUTORIAL.md](TUTORIAL.md) for complete application guide
- Check [README.md](README.md) for project overview

## Need Help?

Check the logs:
```bash
make docker-logs
```

Rebuild from scratch:
```bash
make docker-clean
make docker-build
make docker-up
```

---

**That's it!** You now have a fully containerized RAG system running. 🎉
