#!/usr/bin/env python3
"""Development scripts to replace Makefile functionality."""

import os
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: str, cwd: Path = None) -> int:
    """Run a command and return exit code."""
    print(f"→ {cmd}")
    return subprocess.run(cmd, shell=True, cwd=cwd).returncode


def setup():
    """Install dependencies for development."""
    print("🔧 Setting up development environment...")

    # Install production dependencies
    if run_cmd("uv sync") != 0:
        print("❌ Failed to install dependencies")
        return 1

    # Install dev dependencies
    if run_cmd("uv sync --group dev") != 0:
        print("❌ Failed to install dev dependencies")
        return 1

    # Install pre-commit hooks
    if run_cmd("uv run pre-commit install") != 0:
        print("⚠️  Pre-commit installation failed (optional)")

    # Create .env if not exists
    if not Path(".env").exists():
        print("📝 Creating .env from template...")
        if Path(".env.example").exists():
            import shutil
            shutil.copy(".env.example", ".env")
            print("⚠️  Please edit .env and add your OPENAI_API_KEY")

    print("✅ Setup complete!")
    print("\nNext steps:")
    print("1. Edit .env and add your OPENAI_API_KEY")
    print("2. Run: python scripts.py serve")
    return 0


def serve():
    """Start the development server."""
    return run_cmd("uv run uvicorn app:app --host 0.0.0.0 --port 8000 --reload")


def test():
    """Run the test suite."""
    return run_cmd("uv run pytest tests/ -v")


def lint():
    """Run linting and type checking."""
    print("🔍 Running linter...")
    exit_code = run_cmd("uv run ruff check .")
    if exit_code == 0:
        print("🔍 Running type checker...")
        exit_code = run_cmd("uv run mypy . --ignore-missing-imports")
    return exit_code


def format_code():
    """Format code with black and ruff."""
    print("🎨 Formatting code...")
    exit_code = run_cmd("uv run black .")
    if exit_code == 0:
        exit_code = run_cmd("uv run ruff format .")
    return exit_code


def clean():
    """Clean up cache files and build artifacts."""
    print("🧹 Cleaning up...")
    patterns = [
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        "*.pyc",
        "*.pyo",
        ".ruff_cache"
    ]

    for pattern in patterns:
        run_cmd(f"find . -name '{pattern}' -type d -exec rm -rf {{}} + 2>/dev/null || true")
        run_cmd(f"find . -name '{pattern}' -delete 2>/dev/null || true")

    print("✅ Cleanup complete")
    return 0


def docker_up():
    """Start Docker services."""
    if not Path(".env").exists():
        print("⚠️  .env file not found. Creating from template...")
        if Path(".env.example").exists():
            import shutil
            shutil.copy(".env.example", ".env")
            print("⚠️  Please edit .env and add your OPENAI_API_KEY")
            return 1

    return run_cmd("docker-compose up -d")


def docker_down():
    """Stop Docker services."""
    return run_cmd("docker-compose down")


def docker_logs():
    """View Docker logs."""
    return run_cmd("docker-compose logs -f")


def help_menu():
    """Show available commands."""
    print("DSPy RAG+Extract - Development Scripts")
    print("")
    print("Available commands:")
    print("  setup       - Install dependencies and setup development environment")
    print("  serve       - Start development server with hot reload")
    print("  test        - Run test suite")
    print("  lint        - Run linting and type checking")
    print("  format      - Format code with black and ruff")
    print("  clean       - Clean cache files")
    print("  docker-up   - Start Docker services")
    print("  docker-down - Stop Docker services")
    print("  docker-logs - View Docker logs")
    print("  help        - Show this help")
    print("")
    print("Usage: python scripts.py <command>")


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        help_menu()
        return 1

    command = sys.argv[1]

    commands = {
        "setup": setup,
        "serve": serve,
        "test": test,
        "lint": lint,
        "format": format_code,
        "clean": clean,
        "docker-up": docker_up,
        "docker-down": docker_down,
        "docker-logs": docker_logs,
        "help": help_menu,
    }

    if command not in commands:
        print(f"❌ Unknown command: {command}")
        help_menu()
        return 1

    return commands[command]()


if __name__ == "__main__":
    sys.exit(main())