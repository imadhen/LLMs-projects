"""Environment and YAML configuration helpers."""

from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_environment(env_file: str | Path | None = None, *, override: bool = False) -> bool:
    """Load variables from an explicit .env file or the project-root .env file."""
    path = Path(env_file) if env_file is not None else PROJECT_ROOT / ".env"
    return load_dotenv(dotenv_path=path, override=override)


def read_yaml(path: str | Path) -> Any:
    """Read a YAML file, resolving relative paths from the current directory."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)
