import logging

def get_logger(name: str = "heartml") -> logging.Logger:
    """
    HIPAA-minded logging:
    - No raw row dumps
    - No free-text fields
    - No identifiers
    Keep logs limited to counts, shapes, and aggregate stats.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(name)s - %(message)s")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
