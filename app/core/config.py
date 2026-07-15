from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / "config" / ".env")


@dataclass(slots=True)
class Settings:
    database_url: str = field(
        default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./industrial_defects.sqlite3")
    )
    model_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("MODEL_PATH", "artifacts/train/weights/best.pt")
        ).resolve()
    )
    output_dir: Path = field(
        default_factory=lambda: Path(os.getenv("OUTPUT_DIR", "outputs")).resolve()
    )
    confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
    )
    max_upload_bytes: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    )

    def __post_init__(self) -> None:
        self.model_path = Path(self.model_path).resolve()
        self.output_dir = Path(self.output_dir).resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()
