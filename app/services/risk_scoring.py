import logging
from typing import Dict

from app.core.config import settings

logger = logging.getLogger(__name__)


def compute_risk_score(
    face_match_score: float,
    liveness_score: float,
    ocr_confidence: float,
    fraud_score: float,
) -> Dict:
    """
    Compute overall risk score and determine KYC status.

    Risk score: 0.0 (no risk) to 1.0 (highest risk)
    Lower = better (safer user)

    Returns: {"risk_score": float, "status": str, "explanation": list}
    """
    explanation = []

    # Invert positive signals to risk (higher = worse)
    face_risk = 1.0 - face_match_score
    liveness_risk = 1.0 - liveness_score
    ocr_risk = 1.0 - ocr_confidence
    fraud_risk = fraud_score

    # Weighted risk score
    risk_score = (
        face_risk * settings.WEIGHT_FACE_MATCH
        + liveness_risk * settings.WEIGHT_LIVENESS
        + ocr_risk * settings.WEIGHT_OCR_CONFIDENCE
        + fraud_risk * settings.WEIGHT_FRAUD
    )
    risk_score = round(min(max(risk_score, 0.0), 1.0), 4)

    # Generate explanations
    # Face match explanations
    if face_match_score >= settings.FACE_MATCH_APPROVE:
        explanation.append("High face similarity")
    elif face_match_score >= settings.FACE_MATCH_REVIEW:
        explanation.append("Moderate face similarity - needs review")
    else:
        explanation.append("Low face similarity - potential mismatch")

    # Liveness explanations
    if liveness_score >= settings.LIVENESS_THRESHOLD:
        explanation.append("Liveness passed")
    else:
        explanation.append("Liveness check failed - possible spoof")

    # OCR explanations
    if ocr_confidence >= 0.8:
        explanation.append("OCR confidence high")
    elif ocr_confidence >= 0.5:
        explanation.append("OCR confidence moderate")
    else:
        explanation.append("OCR confidence low - document unclear")

    # Fraud explanations
    if fraud_score < 0.2:
        explanation.append("No fraud indicators detected")
    elif fraud_score < 0.5:
        explanation.append("Minor fraud indicators present")
    else:
        explanation.append("Significant fraud indicators detected")

    # Determine status based on thresholds
    status = _determine_status(face_match_score, liveness_score, ocr_confidence, fraud_score, risk_score)

    return {
        "risk_score": risk_score,
        "status": status,
        "explanation": explanation,
    }


def _determine_status(
    face_match_score: float,
    liveness_score: float,
    ocr_confidence: float,
    fraud_score: float,
    risk_score: float,
) -> str:
    """Determine KYC approval status."""
    # Auto-reject conditions
    if face_match_score < settings.FACE_MATCH_REJECT:
        return "rejected"
    if fraud_score > 0.7:
        return "rejected"
    if liveness_score < 0.3:
        return "rejected"

    # Auto-approve conditions (more realistic thresholds)
    if (
        face_match_score >= settings.FACE_MATCH_APPROVE
        and liveness_score >= settings.LIVENESS_THRESHOLD
        and ocr_confidence >= 0.5
        and fraud_score < 0.35
        and risk_score < 0.25
    ):
        return "approved"

    # Everything else goes to manual review
    return "manual_review"
