from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # App
    APP_NAME: str = "Aarna KYC"
    DEBUG: bool = True

    # MongoDB
    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DB_NAME: str = "aarna_kyc"

    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    UPLOAD_DIR: Path = BASE_DIR / "uploads"
    MODELS_DIR: Path = BASE_DIR / "models"
    ANTI_SPOOF_MODEL_DIR: Path = MODELS_DIR / "anti_spoof"

    # Face matching thresholds
    FACE_MATCH_APPROVE: float = 0.55
    FACE_MATCH_REVIEW: float = 0.40
    FACE_MATCH_REJECT: float = 0.30

    # Liveness threshold
    LIVENESS_THRESHOLD: float = 0.5

    # Risk scoring weights
    WEIGHT_FACE_MATCH: float = 0.35
    WEIGHT_LIVENESS: float = 0.25
    WEIGHT_OCR_CONFIDENCE: float = 0.20
    WEIGHT_FRAUD: float = 0.20

    class Config:
        env_file = ".env"
        extra = "allow"


settings = Settings()

# Ensure upload directory exists
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
