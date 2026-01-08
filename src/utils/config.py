"""
Configuration Management

Load and save configuration files.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml
from loguru import logger


def load_config(
    config_path: Union[str, Path],
    default_config: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        default_config: Default configuration to merge with
        
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    
    config = default_config.copy() if default_config else {}
    
    if config_path.exists():
        with open(config_path, 'r') as f:
            file_config = yaml.safe_load(f)
            if file_config:
                config = _deep_merge(config, file_config)
        logger.info(f"Loaded config from {config_path}")
    else:
        logger.warning(f"Config file not found: {config_path}")
    
    return config


def save_config(
    config: Dict[str, Any],
    config_path: Union[str, Path],
) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    logger.info(f"Saved config to {config_path}")


def _deep_merge(base: Dict, update: Dict) -> Dict:
    """Deep merge two dictionaries."""
    result = base.copy()
    
    for key, value in update.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    
    return result

