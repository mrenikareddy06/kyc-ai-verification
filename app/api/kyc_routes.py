import uuid
import os
import logging
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request
from bson import ObjectId
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.config import settings
from app.database.mongodb import get_database
from app.services.kyc_service import process_kyc
from app.schemas.kyc import KYCResponse, KYCStatusResponse
from app.utils.image_processing import save_upload

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/kyc", tags=["KYC"])

# Rate limiter
limiter = Limiter(key_func=get_remote_address)

# Max file size: 10MB
MAX_FILE_SIZE = 10 * 1024 * 1024


@router.post("/verify", response_model=KYCResponse)
@limiter.limit("10/minute")
async def verify_kyc(
    request: Request,
    document: UploadFile = File(..., description="Aadhaar/PAN document image"),
    selfie: UploadFile = File(..., description="Live selfie image"),
    document_type: str = Form(default="aadhaar", description="Document type: aadhaar or pan"),
):
    """
    Main KYC verification endpoint.
    Upload document + selfie -> get verification result.
    """
    # Validate file types
    allowed_types = ["image/jpeg", "image/png", "image/jpg", "image/webp"]
    if document.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail=f"Invalid document file type: {document.content_type}")
    if selfie.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail=f"Invalid selfie file type: {selfie.content_type}")

    # Validate document type
    if document_type not in ["aadhaar", "pan"]:
        raise HTTPException(status_code=400, detail="document_type must be 'aadhaar' or 'pan'")

    # Save uploaded files
    request_id = str(uuid.uuid4())[:8]
    doc_ext = document.filename.split(".")[-1] if document.filename else "jpg"
    selfie_ext = selfie.filename.split(".")[-1] if selfie.filename else "jpg"

    # Sanitize extensions
    doc_ext = doc_ext[:5].replace("..", "").replace("/", "").replace("\\", "")
    selfie_ext = selfie_ext[:5].replace("..", "").replace("/", "").replace("\\", "")

    doc_filename = f"{request_id}_doc.{doc_ext}"
    selfie_filename = f"{request_id}_selfie.{selfie_ext}"

    doc_bytes = await document.read()
    selfie_bytes = await selfie.read()

    # Check file sizes
    if len(doc_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="Document file too large (max 10MB)")
    if len(selfie_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="Selfie file too large (max 10MB)")

    doc_path = save_upload(doc_bytes, doc_filename, settings.UPLOAD_DIR)
    selfie_path = save_upload(selfie_bytes, selfie_filename, settings.UPLOAD_DIR)

    # Run KYC pipeline
    try:
        result = await process_kyc(doc_path, selfie_path, document_type)
    except Exception as e:
        logger.error(f"KYC processing failed: {e}")
        raise HTTPException(status_code=500, detail="KYC processing failed. Please try again.")
    finally:
        # Cleanup uploaded files after processing
        for path in [doc_path, selfie_path]:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass

    # Format response
    return KYCResponse(
        id=str(result.get("_id", request_id)),
        status=result["status"],
        face_match_score=result["face_match"]["score"],
        liveness_score=result["liveness"]["score"],
        ocr_confidence=result["ocr_data"]["confidence"],
        fraud_score=result["fraud_check"]["fraud_score"],
        risk_score=result["risk_score"],
        explanation=result["explanation"],
        ocr_data=result["ocr_data"],
        created_at=result["created_at"],
    )


@router.get("/status/{record_id}", response_model=KYCStatusResponse)
async def get_kyc_status(record_id: str):
    """Get the status of a KYC verification by ID."""
    db = get_database()
    if db is None:
        raise HTTPException(status_code=503, detail="Database not available")

    try:
        record = await db.kyc_records.find_one({"_id": ObjectId(record_id)})
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid record ID format")

    if not record:
        raise HTTPException(status_code=404, detail="KYC record not found")

    return KYCStatusResponse(
        id=str(record["_id"]),
        status=record["status"],
        risk_score=record["risk_score"],
        explanation=record["explanation"],
    )


@router.get("/records")
async def list_kyc_records(skip: int = 0, limit: int = 20):
    """List recent KYC records."""
    db = get_database()
    if db is None:
        raise HTTPException(status_code=503, detail="Database not available")

    cursor = db.kyc_records.find().sort("created_at", -1).skip(skip).limit(limit)
    records = []
    async for record in cursor:
        records.append({
            "id": str(record["_id"]),
            "status": record["status"],
            "risk_score": record["risk_score"],
            "face_match_score": record["face_match"]["score"],
            "created_at": record["created_at"].isoformat(),
        })

    return {"records": records, "total": len(records)}
