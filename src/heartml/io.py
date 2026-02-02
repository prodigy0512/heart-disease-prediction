from pathlib import Path
import pandas as pd
from .logging_utils import get_logger

logger = get_logger(__name__)

def ensure_dirs(*paths: str) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    logger.info(f"Loaded CSV: path={path}, shape={df.shape}")
    return df

def load_yaml(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def save_text(text: str, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
