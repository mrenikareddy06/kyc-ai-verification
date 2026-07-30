from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class OCRData(BaseModel):
    name: Optional[str] = None
    dob: Optional[str] = None
    document_number: Optional[str] = None
    address: Optional[str] = None
    pincode: Optional[str] = None
    confidence: float = 0.0
    raw_text: Optional[str] = None

class FaceMatchResult(BaseModel):
    score: float = 0.0
    document_face_detected: bool = False
    selfie_face_detected: bool = False


class LivenessResult(BaseModel):
    score: float = 0.0
    is_live: bool = False


class FraudCheckResult(BaseModel):
    ela_score: float = 0.0
    exif_suspicious: bool = False
    is_screenshot: bool = False
    fraud_score: float = 0.0
    
class KYCResponse(BaseModel):
    id: str
    status: str = Field(..., description="approved | manual_review | rejected")
    face_match_score: float
    liveness_score: float
    ocr_confidence: float
    fraud_score: float
    risk_score: float
    explanation: List[str]
    ocr_data: OCRData
    created_at: datetime


class KYCStatusResponse(BaseModel):
    id: str
    status: str
    risk_score: float
    explanation: List[str]
