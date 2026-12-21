"""
Configuration Loader and Parser.
Reads YAML configuration files and returns strongly-typed dictionaries.
"""

import os
import sys
import yaml
from typing import Dict, Any
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.paths import CONFIG_PATH


def load_config(config_path: str = CONFIG_PATH) -> Dict[str, Any]:
    """
    Loads YAML project configuration file safely.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config
