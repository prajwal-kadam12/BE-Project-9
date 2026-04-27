"""
Configuration management utilities for battery health monitoring system.

Provides utilities for loading, saving, and validating configuration files
in YAML and JSON formats with environment variable support.
"""

import os
import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional, Union
import logging
from dataclasses import dataclass, asdict, fields
from copy import deepcopy

logger = logging.getLogger(__name__)


@dataclass
class DatabaseConfig:
    """Database configuration settings."""
    host: str = "localhost"
    port: int = 5432
    database: str = "battery_monitor"
    username: str = "postgres"
    password: str = ""
    ssl_mode: str = "prefer"


@dataclass
class ModelConfig:
    """Model configuration settings."""
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    attention_type: str = "additive"
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 100
    window_size: int = 15


@dataclass
class PreprocessingConfig:
    """Preprocessing configuration settings."""
    use_ceemdan: bool = True
    ceemdan_method: str = "auto"
    scaler_type: str = "minmax"
    test_size: float = 0.2
    validation_size: float = 0.1


@dataclass
class PSOConfig:
    """PSO optimization configuration settings."""
    n_particles: int = 20
    max_iterations: int = 30
    c1: float = 0.5
    c2: float = 0.3
    w: float = 0.9
    early_stopping_patience: int = 5


@dataclass
class ApplicationConfig:
    """Main application configuration."""
    app_name: str = "Battery Health Monitor"
    version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"
    data_dir: str = "data"
    models_dir: str = "models_saved"
    figures_dir: str = "figures"
    logs_dir: str = "logs"
    
    # Sub-configurations
    database: DatabaseConfig = None
    model: ModelConfig = None
    preprocessing: PreprocessingConfig = None
    pso: PSOConfig = None
    
    def __post_init__(self):
        """Initialize sub-configurations if not provided."""
        if self.database is None:
            self.database = DatabaseConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.preprocessing is None:
            self.preprocessing = PreprocessingConfig()
        if self.pso is None:
            self.pso = PSOConfig()


class ConfigManager:
    """
    Configuration manager for loading, saving, and validating configurations.
    
    Supports YAML and JSON formats with environment variable substitution
    and validation against dataclass schemas.
    """
    
    def __init__(self, config_dir: str = "config"):
        """
        Initialize configuration manager.
        
        Args:
            config_dir: Directory containing configuration files
        """
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        
        # Cache for loaded configurations
        self._config_cache = {}
        
        logger.info(f"ConfigManager initialized with directory: {self.config_dir}")
    
    def load_config(self, 
                   config_path: Union[str, Path], 
                   config_class: type = ApplicationConfig,
                   use_cache: bool = True) -> Any:
        """
        Load configuration from file.
        
        Args:
            config_path: Path to configuration file
            config_class: Dataclass to instantiate with loaded data
            use_cache: Whether to use cached configuration
            
        Returns:
            Configuration instance
        """
        config_path = Path(config_path)
        
        # Check cache first
        cache_key = str(config_path.absolute())
        if use_cache and cache_key in self._config_cache:
            logger.debug(f"Loading configuration from cache: {config_path}")
            return self._config_cache[cache_key]
        
        try:
            # Load configuration file
            if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
                config_data = self._load_yaml(config_path)
            elif config_path.suffix.lower() == '.json':
                config_data = self._load_json(config_path)
            else:
                raise ValueError(f"Unsupported config file format: {config_path.suffix}")
            
            # Apply environment variable substitution
            config_data = self._substitute_env_vars(config_data)
            
            # Validate and instantiate configuration
            config_instance = self._instantiate_config(config_data, config_class)
            
            # Cache the configuration
            if use_cache:
                self._config_cache[cache_key] = config_instance
            
            logger.info(f"Configuration loaded successfully: {config_path}")
            return config_instance
            
        except Exception as e:
            logger.error(f"Failed to load configuration from {config_path}: {e}")
            raise
    
    def save_config(self, 
                   config: Any, 
                   config_path: Union[str, Path],
                   format: str = 'yaml') -> None:
        """
        Save configuration to file.
        
        Args:
            config: Configuration object to save
            config_path: Path to save configuration
            format: File format ('yaml' or 'json')
        """
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # Convert config to dictionary
            if hasattr(config, '__dict__'):
                config_dict = asdict(config) if hasattr(asdict, '__call__') else vars(config)
            else:
                config_dict = config
            
            # Save in specified format
            if format.lower() == 'yaml':
                self._save_yaml(config_dict, config_path)
            elif format.lower() == 'json':
                self._save_json(config_dict, config_path)
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            logger.info(f"Configuration saved: {config_path}")
            
        except Exception as e:
            logger.error(f"Failed to save configuration to {config_path}: {e}")
            raise
    
    def _load_yaml(self, file_path: Path) -> Dict[str, Any]:
        """Load YAML configuration file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML format in {file_path}: {e}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {file_path}")
    
    def _load_json(self, file_path: Path) -> Dict[str, Any]:
        """Load JSON configuration file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format in {file_path}: {e}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {file_path}")
    
    def _save_yaml(self, data: Dict[str, Any], file_path: Path) -> None:
        """Save data to YAML file."""
        with open(file_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, indent=2, sort_keys=False)
    
    def _save_json(self, data: Dict[str, Any], file_path: Path) -> None:
        """Save data to JSON file."""
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, sort_keys=False)
    
    def _substitute_env_vars(self, data: Any) -> Any:
        """
        Recursively substitute environment variables in configuration data.
        
        Environment variables should be specified as ${VAR_NAME} or ${VAR_NAME:default_value}
        """
        if isinstance(data, dict):
            return {key: self._substitute_env_vars(value) for key, value in data.items()}
        elif isinstance(data, list):
            return [self._substitute_env_vars(item) for item in data]
        elif isinstance(data, str):
            return self._substitute_string_env_vars(data)
        else:
            return data
    
    def _substitute_string_env_vars(self, text: str) -> str:
        """Substitute environment variables in a string."""
        import re
        
        # Pattern to match ${VAR_NAME} or ${VAR_NAME:default}
        pattern = r'\$\{([^}:]+)(?::([^}]*))?\}'
        
        def replace_var(match):
            var_name = match.group(1)
            default_value = match.group(2) if match.group(2) is not None else ""
            
            env_value = os.getenv(var_name)
            if env_value is not None:
                return env_value
            elif default_value:
                return default_value
            else:
                logger.warning(f"Environment variable '{var_name}' not found and no default provided")
                return match.group(0)  # Return original if not found
        
        return re.sub(pattern, replace_var, text)
    
    def _instantiate_config(self, data: Dict[str, Any], config_class: type) -> Any:
        """
        Instantiate configuration dataclass from dictionary data.
        
        Args:
            data: Configuration data dictionary
            config_class: Dataclass to instantiate
            
        Returns:
            Configuration instance
        """
        try:
            # Handle nested configurations
            if hasattr(config_class, '__dataclass_fields__'):
                # Process nested dataclasses
                processed_data = {}
                
                for field in fields(config_class):
                    field_name = field.name
                    field_type = field.type
                    
                    if field_name in data:
                        field_value = data[field_name]
                        
                        # Check if field is a nested dataclass
                        if hasattr(field_type, '__dataclass_fields__'):
                            if isinstance(field_value, dict):
                                processed_data[field_name] = self._instantiate_config(field_value, field_type)
                            else:
                                processed_data[field_name] = field_value
                        else:
                            processed_data[field_name] = field_value
                    else:
                        # Use default value if not provided
                        if field.default is not field.default_factory:
                            processed_data[field_name] = field.default
                        elif field.default_factory is not field.default_factory:
                            processed_data[field_name] = field.default_factory()
                
                return config_class(**processed_data)
            else:
                # Not a dataclass, return as-is or attempt direct instantiation
                return config_class(**data) if data else config_class()
                
        except Exception as e:
            logger.error(f"Failed to instantiate {config_class.__name__}: {e}")
            raise ValueError(f"Invalid configuration for {config_class.__name__}: {e}")
    
    def validate_config(self, config: Any) -> bool:
        """
        Validate configuration object.
        
        Args:
            config: Configuration object to validate
            
        Returns:
            True if valid, raises exception otherwise
        """
        try:
            # Basic validation - ensure required fields are present and valid
            if hasattr(config, '__dataclass_fields__'):
                for field in fields(config):
                    field_value = getattr(config, field.name)
                    
                    # Check for None values where not allowed
                    if field_value is None and field.default is field.default_factory:
                        raise ValueError(f"Required field '{field.name}' is None")
                    
                    # Validate nested configurations
                    if hasattr(field.type, '__dataclass_fields__') and field_value is not None:
                        self.validate_config(field_value)
            
            logger.debug(f"Configuration validation passed for {type(config).__name__}")
            return True
            
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            raise
    
    def merge_configs(self, base_config: Any, override_config: Dict[str, Any]) -> Any:
        """
        Merge override configuration into base configuration.
        
        Args:
            base_config: Base configuration object
            override_config: Dictionary with override values
            
        Returns:
            Merged configuration object
        """
        # Convert base config to dict
        if hasattr(base_config, '__dict__'):
            base_dict = asdict(base_config) if hasattr(asdict, '__call__') else vars(base_config)
        else:
            base_dict = deepcopy(base_config)
        
        # Recursively merge configurations
        merged_dict = self._deep_merge_dicts(base_dict, override_config)
        
        # Instantiate merged configuration
        return self._instantiate_config(merged_dict, type(base_config))
    
    def _deep_merge_dicts(self, base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """Deep merge two dictionaries."""
        merged = deepcopy(base)
        
        for key, value in override.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = self._deep_merge_dicts(merged[key], value)
            else:
                merged[key] = deepcopy(value)
        
        return merged
    
    def get_default_config(self, config_class: type = ApplicationConfig) -> Any:
        """Get default configuration instance."""
        return config_class()
    
    def clear_cache(self) -> None:
        """Clear configuration cache."""
        self._config_cache.clear()
        logger.debug("Configuration cache cleared")


# Global configuration manager instance
_config_manager = ConfigManager()


def load_config(config_path: Union[str, Path], 
               config_class: type = ApplicationConfig,
               use_cache: bool = True) -> Any:
    """
    Load configuration from file using global config manager.
    
    Args:
        config_path: Path to configuration file
        config_class: Configuration class to instantiate
        use_cache: Whether to use cached configuration
        
    Returns:
        Configuration instance
    """
    return _config_manager.load_config(config_path, config_class, use_cache)


def save_config(config: Any, 
               config_path: Union[str, Path],
               format: str = 'yaml') -> None:
    """
    Save configuration to file using global config manager.
    
    Args:
        config: Configuration object to save
        config_path: Path to save configuration
        format: File format ('yaml' or 'json')
    """
    _config_manager.save_config(config, config_path, format)


def get_config_from_env(prefix: str = 'BATTERY_MONITOR') -> Dict[str, Any]:
    """
    Get configuration values from environment variables with specified prefix.
    
    Args:
        prefix: Environment variable prefix
        
    Returns:
        Dictionary of configuration values
    """
    config = {}
    prefix = f"{prefix}_" if not prefix.endswith('_') else prefix
    
    for key, value in os.environ.items():
        if key.startswith(prefix):
            config_key = key[len(prefix):].lower()
            
            # Convert to appropriate types
            if value.lower() in ('true', 'false'):
                config[config_key] = value.lower() == 'true'
            elif value.isdigit():
                config[config_key] = int(value)
            elif '.' in value and value.replace('.', '').isdigit():
                config[config_key] = float(value)
            else:
                config[config_key] = value
    
    return config


def create_default_config_file(output_path: Union[str, Path] = "config/default.yaml") -> None:
    """
    Create a default configuration file with all available options.
    
    Args:
        output_path: Path where to save the default configuration
    """
    default_config = ApplicationConfig()
    save_config(default_config, output_path, format='yaml')
    logger.info(f"Default configuration file created: {output_path}")


if __name__ == '__main__':
    # Demo configuration management
    import tempfile
    
    # Create default config
    default_config = ApplicationConfig()
    default_config.app_name = "Demo Battery Monitor"
    default_config.model.hidden_size = 128
    default_config.preprocessing.window_size = 20
    
    print("Default Configuration:")
    print(f"App Name: {default_config.app_name}")
    print(f"Model Hidden Size: {default_config.model.hidden_size}")
    print(f"Window Size: {default_config.preprocessing.window_size}")
    
    # Save and reload config
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        temp_path = f.name
    
    try:
        save_config(default_config, temp_path)
        loaded_config = load_config(temp_path)
        
        print(f"\nLoaded Configuration:")
        print(f"App Name: {loaded_config.app_name}")
        print(f"Model Hidden Size: {loaded_config.model.hidden_size}")
        print(f"Window Size: {loaded_config.preprocessing.window_size}")
        
        # Test environment variable substitution
        os.environ['TEST_APP_NAME'] = 'Environment Test App'
        
        # Create config with env var
        with open(temp_path, 'w') as f:
            yaml.dump({
                'app_name': '${TEST_APP_NAME:Default App}',
                'model': {'hidden_size': 64}
            }, f)
        
        env_config = load_config(temp_path, use_cache=False)
        print(f"\nEnvironment Variable Test:")
        print(f"App Name: {env_config.app_name}")
        
    finally:
        # Clean up
        os.unlink(temp_path)
        if 'TEST_APP_NAME' in os.environ:
            del os.environ['TEST_APP_NAME']
