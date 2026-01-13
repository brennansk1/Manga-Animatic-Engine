import logging
import os
from datetime import datetime

# Ensure logs directory exists
os.makedirs('logs', exist_ok=True)

def get_logger(name: str, log_level: int = logging.INFO) -> logging.Logger:
    """
    Centralized logger configuration.

    Args:
        name: Logger name, typically __name__
        log_level: Logging level (e.g., logging.DEBUG, logging.INFO)

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    if logger.hasHandlers():
        return logger  # Already configured

    logger.setLevel(log_level)

    # Formatter with timestamp
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # File handler
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f"{name.replace('.', '_')}_{timestamp}.log"
    file_handler = logging.FileHandler(os.path.join('logs', log_file))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Optional: Console handler for development
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger

# Custom exceptions
class NanoBananaError(Exception):
    """Base exception for Nano Banana project."""
    pass

class ModelLoadError(NanoBananaError):
    """Raised when model loading fails."""
    pass

class FileProcessingError(NanoBananaError):
    """Raised when file processing fails."""
    pass

class ConfigurationError(NanoBananaError):
    """Raised when configuration is invalid."""
    pass

class ResourceExhaustionError(NanoBananaError):
    """Raised when resources like VRAM are exhausted."""
    pass

class NetworkError(NanoBananaError):
    """Raised when network operations fail."""
    pass