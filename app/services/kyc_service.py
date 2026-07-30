import logging
from datetime import datetime
from typing import Dict

import numpy as np

from app.database.mongodb import get_database
from app.models.kyc_record import kyc_record_model
from app.pipelines.ocr_pipeline import extract_ocr_fields
from app.pipelines.face_pipeline import compare_faces, get_face_bbox
from app.pipelines.liveness_pipeline import detect_liveness
from app.utils.fraud_detection import run_fraud_checks
from app.services.risk_scoring import compute_risk_score

logger = logging.getLogger(__name__)


async def process_kyc(
    document_path: str,
    selfie_path: str,
    document_type: str = "aadhaar",
) -> Dict:
    """
    Full KYC processing orchestrator.
    Runs all pipelines and stores result in MongoDB.

    Pipeline order:
    1. OCR extraction
    2. Face comparison (document vs selfie)
    3. Liveness detection on selfie
    4. Fraud detection on document
    5. Risk scoring
    6. Status determination

    Returns the complete KYC result dict.
    """
    logger.info(f"Starting KYC processing: doc={document_path}, selfie={selfie_path}")

    # Create initial record
    record = kyc_record_model(document_path, selfie_path, document_type)

    # Step 1: OCR
    logger.info("Running OCR pipeline...")
    try:
        ocr_result = extract_ocr_fields(document_path)
        record["ocr_data"] = ocr_result
    except Exception as e:
        logger.error(f"OCR pipeline failed: {e}")
        record["ocr_data"]["confidence"] = 0.0

    # Step 2: Face Comparison
    logger.info("Running face comparison pipeline...")
    try:
        face_result = compare_faces(document_path, selfie_path)
        record["face_match"] = face_result
    except Exception as e:
        logger.error(f"Face pipeline failed: {e}")

    # Step 3: Liveness Detection
    logger.info("Running liveness detection...")
    try:
        # Get face bbox from selfie for targeted liveness
        face_bbox = get_face_bbox(selfie_path)
        liveness_result = detect_liveness(selfie_path, face_bbox)
        record["liveness"] = liveness_result
    except Exception as e:
        logger.error(f"Liveness pipeline failed: {e}")

    # Step 4: Fraud Detection
    logger.info("Running fraud detection...")
    try:
        fraud_result = run_fraud_checks(document_path)
        record["fraud_check"] = fraud_result
    except Exception as e:
        logger.error(f"Fraud detection failed: {e}")

    # Step 5: Risk Scoring
    logger.info("Computing risk score...")
    face_match_score = record["face_match"]["score"]
    liveness_score = record["liveness"]["score"]
    ocr_confidence = record["ocr_data"]["confidence"]
    fraud_score = record["fraud_check"]["fraud_score"]

    risk_result = compute_risk_score(
        face_match_score=face_match_score,
        liveness_score=liveness_score,
        ocr_confidence=ocr_confidence,
        fraud_score=fraud_score,
    )

    record["risk_score"] = risk_result["risk_score"]
    record["status"] = risk_result["status"]
    record["explanation"] = risk_result["explanation"]
    record["updated_at"] = datetime.utcnow()

    # Step 6: Store in MongoDB
    # Convert numpy types to native Python for MongoDB serialization
    record = _convert_numpy_types(record)

    db = get_database()
    if db is not None:
        try:
            result = await db.kyc_records.insert_one(record)
            record["_id"] = str(result.inserted_id)
            logger.info(f"KYC record stored: {record['_id']} -> {record['status']}")
        except Exception as e:
            record["_id"] = "db-write-failed"
            logger.warning(f"Failed to store KYC record in MongoDB: {e}")
    else:
        record["_id"] = "no-db-connection"
        logger.warning("MongoDB not connected, record not persisted")

    return record


def _convert_numpy_types(obj):
    """Recursively convert numpy types to native Python types."""
    if isinstance(obj, dict):
        return {k: _convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_numpy_types(item) for item in obj]
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
