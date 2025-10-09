#!/usr/bin/env python3
"""Simple health check script for production monitoring."""

import sys
import requests
import time
from typing import Dict, Any


def check_health(base_url: str = "http://localhost:8000") -> Dict[str, Any]:
    """Check application health and return status."""
    try:
        # Check basic health
        response = requests.get(f"{base_url}/health", timeout=10)
        if response.status_code != 200:
            return {"status": "unhealthy", "error": f"Health check failed: {response.status_code}"}

        # Check readiness
        response = requests.get(f"{base_url}/ready", timeout=10)
        if response.status_code != 200:
            return {"status": "not_ready", "error": f"Readiness check failed: {response.status_code}"}

        # Get detailed status
        response = requests.get(f"{base_url}/", timeout=10)
        if response.status_code == 200:
            data = response.json()
            return {
                "status": "healthy",
                "corpus_size": data.get("corpus_size", 0),
                "agent_ready": data.get("agent_ready", False),
                "mlflow_enabled": data.get("mlflow_enabled", False),
                "version": data.get("version", "unknown")
            }
        else:
            return {"status": "error", "error": f"Status check failed: {response.status_code}"}

    except requests.exceptions.RequestException as e:
        return {"status": "unreachable", "error": str(e)}


def main():
    """Main health check function."""
    import argparse

    parser = argparse.ArgumentParser(description="Health check for DSPy RAG+Extract")
    parser.add_argument("--url", default="http://localhost:8000", help="Base URL to check")
    parser.add_argument("--json", action="store_true", help="Output JSON format")
    args = parser.parse_args()

    result = check_health(args.url)

    if args.json:
        import json
        print(json.dumps(result, indent=2))
    else:
        status = result["status"]
        if status == "healthy":
            print(f"✅ Service is healthy")
            print(f"   Corpus size: {result['corpus_size']}")
            print(f"   Agent ready: {result['agent_ready']}")
            print(f"   MLflow enabled: {result['mlflow_enabled']}")
            print(f"   Version: {result['version']}")
        else:
            print(f"❌ Service is {status}")
            if "error" in result:
                print(f"   Error: {result['error']}")

    # Exit with appropriate code
    if result["status"] == "healthy":
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()