"""Application configuration for anotBLiss.

All secrets are loaded exclusively from environment variables (or a local .env file
excluded from Git). Never hardcode API keys or commit research datasets.
"""
from __future__ import annotations

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

INSTANCE_DIR = BASE_DIR / "instance"
UPLOAD_DIR = INSTANCE_DIR / "uploads"
CACHE_DIR = INSTANCE_DIR / "cache"
DB_PATH = Path(os.getenv("DATABASE_PATH", str(INSTANCE_DIR / "anotbliss.db")))

INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _load_or_create_secret_key() -> str:
    env_key = os.getenv("SECRET_KEY", "").strip()
    if env_key:
        return env_key
    secret_file = INSTANCE_DIR / ".secret_key"
    if secret_file.exists():
        stored = secret_file.read_text(encoding="utf-8").strip()
        if stored:
            return stored
    generated = secrets.token_hex(32)
    secret_file.write_text(generated, encoding="utf-8")
    return generated


SECRET_KEY = _load_or_create_secret_key()

# Dataset root defaults to the parent folder of anotbliss/
DATASET_ROOT = Path(os.getenv("DATASET_ROOT", str(BASE_DIR.parent))).resolve()

BRAINWEB_DIR = Path(
    os.getenv("BRAINWEB_DIR", str(DATASET_ROOT / "AnotBliss_BrainWeb_Normal_and_MS_Datasets"))
)
KVASIR_V2_DIR = Path(os.getenv("KVASIR_V2_DIR", str(DATASET_ROOT / "kvasir-dataset-v2")))
KVASIR_SEG_DIR = Path(os.getenv("KVASIR_SEG_DIR", str(DATASET_ROOT / "kvasir-seg" / "Kvasir-SEG")))
BUS_UCLM_DIR = Path(
    os.getenv(
        "BUS_UCLM_DIR",
        str(
            DATASET_ROOT
            / "BUS-UCLM Breast ultrasound lesion segmentation dataset"
            / "BUS-UCLM Breast ultrasound lesion segmentation dataset"
            / "BUS-UCLM"
        ),
    )
)
SAMPLE_100_DIR = Path(os.getenv("SAMPLE_100_DIR", str(DATASET_ROOT / "sample_100")))
C3VD_DIR = Path(os.getenv("C3VD_DIR", str(DATASET_ROOT / "trans_t1_a" / "trans_t1_a")))

# Permitted AI models: STRICTLY official Google Gemma 4 only
ALLOWED_GEMMA_MODELS = ("gemma-4-26b-a4b-it", "gemma-4-31b-it")
_req_primary = os.getenv("GEMMA_PRIMARY_MODEL", "gemma-4-26b-a4b-it").strip()
_req_fallback = os.getenv("GEMMA_FALLBACK_MODEL", "gemma-4-31b-it").strip()

GEMMA_PRIMARY_MODEL = _req_primary if _req_primary in ALLOWED_GEMMA_MODELS else "gemma-4-26b-a4b-it"
GEMMA_FALLBACK_MODEL = (
    _req_fallback
    if _req_fallback in ALLOWED_GEMMA_MODELS and _req_fallback != GEMMA_PRIMARY_MODEL
    else ("gemma-4-31b-it" if GEMMA_PRIMARY_MODEL != "gemma-4-31b-it" else "gemma-4-26b-a4b-it")
)

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024
ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"}

SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"
PERMANENT_SESSION_LIFETIME_SECONDS = 60 * 60 * 8  # 8 hours

# Keep educational sampling fast & deterministic for browsing
KVASIR_V2_SAMPLES_PER_CLASS = int(os.getenv("KVASIR_V2_SAMPLES_PER_CLASS", "4"))
KVASIR_SEG_SAMPLE_LIMIT = int(os.getenv("KVASIR_SEG_SAMPLE_LIMIT", "18"))
BUS_UCLM_SAMPLE_LIMIT = int(os.getenv("BUS_UCLM_SAMPLE_LIMIT", "18"))
SAMPLE_100_LIMIT = int(os.getenv("SAMPLE_100_LIMIT", "18"))
