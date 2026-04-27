"""
Logging utilities for battery health monitoring system.

Provides consistent logging setup across all modules with
configurable levels, formatters, and output destinations.
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Union
import os


def setup_logger(name: str = 'battery_monitor',
                level: Union[str, int] = 'INFO',
                log_dir: Optional[str] = None,
                log_file: Optional[str] = None,
                console_output: bool = True,
                file_output: bool = True) -> logging.Logger:
    """
    Setup and configure logger for battery monitoring system.
    
    Args:
        name: Logger name
        level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL' or int)
        log_dir: Directory for log files (defaults to 'logs/')
        log_file: Specific log file name (defaults to '{name}.log')
        console_output: Whether to output to console
        file_output: Whether to output to file
        
    Returns:
        Configured logger instance
    """
    
    # Create logger
    logger = logging.getLogger(name)
    
    # Clear existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # Set logging level
    if isinstance(level, str):
        numeric_level = getattr(logging, level.upper(), logging.INFO)
    else:
        numeric_level = level
    
    logger.setLevel(numeric_level)
    
    # Create formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # File handler
    if file_output:
        # Setup log directory
        if log_dir is None:
            log_dir = 'logs'
        
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        
        # Setup log file name
        if log_file is None:
            log_file = f'{name}.log'
        
        log_file_path = log_path / log_file
        
        try:
            file_handler = logging.FileHandler(log_file_path)
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except (OSError, IOError) as e:
            # If file logging fails, log to console only
            logger.warning(f"Could not create file handler for {log_file_path}: {e}")
    
    # Prevent propagation to root logger to avoid duplicate messages
    logger.propagate = False
    
    logger.info(f"Logger '{name}' initialized at level {logging.getLevelName(numeric_level)}")
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get existing logger by name.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class LoggerMixin:
    """
    Mixin class to add logging capability to any class.
    
    Usage:
        class MyClass(LoggerMixin):
            def __init__(self):
                super().__init__()
                # self.logger is now available
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logger = get_logger(self.__class__.__name__)


def configure_logging_for_production():
    """Configure logging settings optimized for production deployment."""
    
    # Suppress noisy third-party loggers
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)
    logging.getLogger('torch').setLevel(logging.WARNING)
    logging.getLogger('sklearn').setLevel(logging.WARNING)
    logging.getLogger('plotly').setLevel(logging.WARNING)
    logging.getLogger('streamlit').setLevel(logging.WARNING)
    
    # Set root logger to WARNING to reduce noise
    logging.getLogger().setLevel(logging.WARNING)


def configure_logging_for_development():
    """Configure logging settings for development and debugging."""
    
    # Enable more verbose logging for development
    logging.getLogger('battery_monitor').setLevel(logging.DEBUG)
    logging.getLogger('torch').setLevel(logging.INFO)
    
    # Keep third-party loggers quiet
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)
    logging.getLogger('sklearn').setLevel(logging.WARNING)
    logging.getLogger('plotly').setLevel(logging.WARNING)


class ContextualLogger:
    """
    Contextual logger that automatically adds context information to log messages.
    
    Usage:
        with ContextualLogger('training_session', session_id='123') as logger:
            logger.info("Training started")  # Will include context
    """
    
    def __init__(self, context_name: str, **context_data):
        self.context_name = context_name
        self.context_data = context_data
        self.logger = get_logger(context_name)
        self._original_handlers = None
    
    def __enter__(self):
        # Create contextual formatter
        context_str = ', '.join([f'{k}={v}' for k, v in self.context_data.items()])
        contextual_formatter = logging.Formatter(
            fmt=f'%(asctime)s - {self.context_name}[{context_str}] - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Store original handlers and update formatters
        self._original_handlers = []
        for handler in self.logger.handlers:
            self._original_handlers.append((handler, handler.formatter))
            handler.setFormatter(contextual_formatter)
        
        return self.logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore original formatters
        if self._original_handlers:
            for handler, original_formatter in self._original_handlers:
                handler.setFormatter(original_formatter)


def log_performance(func):
    """
    Decorator to log function execution time and performance metrics.
    
    Usage:
        @log_performance
        def my_function():
            pass
    """
    import time
    import functools
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger = get_logger(func.__module__)
        
        start_time = time.time()
        logger.debug(f"Starting {func.__name__}")
        
        try:
            result = func(*args, **kwargs)
            end_time = time.time()
            execution_time = end_time - start_time
            
            logger.info(f"Completed {func.__name__} in {execution_time:.4f}s")
            return result
            
        except Exception as e:
            end_time = time.time()
            execution_time = end_time - start_time
            
            logger.error(f"Failed {func.__name__} after {execution_time:.4f}s: {e}")
            raise
    
    return wrapper


def setup_streamlit_logger():
    """Setup logger specifically for Streamlit applications."""
    
    # Streamlit-specific logging configuration
    logger = setup_logger(
        name='streamlit_battery_app',
        level='INFO',
        log_dir='logs',
        log_file='streamlit_app.log',
        console_output=False,  # Streamlit handles console output
        file_output=True
    )
    
    # Configure for Streamlit environment
    configure_logging_for_production()
    
    return logger


# Default logger setup for the package
def initialize_package_logging():
    """Initialize default logging for the entire package."""
    
    # Check if we're in a production environment
    is_production = os.getenv('ENVIRONMENT', 'development').lower() == 'production'
    
    if is_production:
        configure_logging_for_production()
        default_level = 'WARNING'
    else:
        configure_logging_for_development()
        default_level = 'INFO'
    
    # Setup main package logger
    main_logger = setup_logger(
        name='battery_monitor',
        level=default_level,
        console_output=True,
        file_output=True
    )
    
    return main_logger


# Initialize logging when module is imported
main_logger = initialize_package_logging()


if __name__ == '__main__':
    # Demo logging functionality
    demo_logger = setup_logger('demo', level='DEBUG')
    
    demo_logger.debug("This is a debug message")
    demo_logger.info("This is an info message")
    demo_logger.warning("This is a warning message")
    demo_logger.error("This is an error message")
    demo_logger.critical("This is a critical message")
    
    # Demo contextual logger
    with ContextualLogger('demo_context', user_id=123, session='test') as ctx_logger:
        ctx_logger.info("This message has context")
        ctx_logger.warning("This warning also has context")
    
    # Demo performance logging
    @log_performance
    def example_function():
        import time
        time.sleep(0.1)
        return "result"
    
    result = example_function()
    print(f"Function returned: {result}")
