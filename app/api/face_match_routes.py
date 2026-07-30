"""
Face Match Routes.
Accepts pre-signed S3 URLs for document and selfie images.
"""
import logging
from fastapi import APIRouter, HTTPException, Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.schemas.face_match import FaceMatchRequest, FaceMatchResult, FaceMatchError
from app.services.face_match_service import process_face_match

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/face-match", tags=["Face Match"])

limiter = Limiter(key_func=get_remote_address)


@router.post(
    "/verify",
    response_model=FaceMatchResult,
    responses={
        200: {
            "description": "Face match result",
            "model": FaceMatchResult,
        },
        400: {
            "description": "Invalid image URL",
            "model": FaceMatchError,
        },
        422: {
            "description": "Validation error (no face detected)",
            "model": FaceMatchError,
        },
    },
)
@limiter.limit("10/minute")
async def verify_face_match(
    request: Request,
    body: FaceMatchRequest,
):
    """
    Face Match Verification.
    
    Accepts pre-signed S3 URLs for document and selfie images.
    Extracts the document portrait, compares it with the selfie,
    and returns a face match confidence score along with mismatch
    indicators and quality checks.
    
    **Response Fields:**
    - faceMatchScore: 0-100 confidence score
    - matchStatus: passed/warning/failed
    - detectedFaceCount: faces found in each image
    - imageQualityWarnings: blur, brightness issues
    - flaggedAnomalies: multiple faces, low confidence, etc.
    """
    logger.info(f"Face match request received")
    
    result = await process_face_match(
        document_url=body.documentImageUrl,
        selfie_url=body.selfieImageUrl,
    )
    
    if result.get("error"):
        error_code = result["errorCode"]
        
        if error_code == "VALIDATION_ERROR":
            raise HTTPException(
                status_code=422,
                detail={
                    "errorCode": result["errorCode"],
                    "field": result["field"],
                    "message": result["message"],
                },
            )
        else:  
            raise HTTPException(
                status_code=400,
                detail={
                    "errorCode": result["errorCode"],
                    "field": result["field"],
                    "message": result["message"],
                },
            )
    
    logger.info(
        f"Face match completed: score={result['faceMatchScore']}, "
        f"status={result['matchStatus']}, "
        f"time={result['meta']['processingTimeMs']}ms"
    )
    
    return FaceMatchResult(**result)
