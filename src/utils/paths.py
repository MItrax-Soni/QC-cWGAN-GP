"""
Central path resolution for the project.

Every file location is derived from the repository root, so the project runs
from any drive or folder. The dataset archive location is resolved, in order, from:
  1. The GAN_DATASET_ZIP environment variable.
  2. dataset.raw_zip_path in configs/config.yaml (relative paths are taken from the project root).
  3. data/raw/archive.zip under the project root.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = str(PROJECT_ROOT / "configs" / "config.yaml")


def project_path(*parts: str) -> str:
    """Returns an absolute path inside the project root."""
    return str(PROJECT_ROOT.joinpath(*parts))


def _resolve_dataset_zip() -> str:
    env_value = os.environ.get("GAN_DATASET_ZIP")
    if env_value:
        return str(Path(env_value).expanduser().resolve())

    configured = None
    try:
        import yaml
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            configured = (yaml.safe_load(f) or {}).get("dataset", {}).get("raw_zip_path")
    except (OSError, ImportError):
        configured = None

    if configured:
        p = Path(configured).expanduser()
        return str(p if p.is_absolute() else PROJECT_ROOT / p)

    return project_path("data", "raw", "archive.zip")


DATASET_ZIP = _resolve_dataset_zip()


def require_file(path: str, description: str) -> str:
    """Raises FileNotFoundError with a clear message if `path` does not exist."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"{description} not found: {path}")
    return path
