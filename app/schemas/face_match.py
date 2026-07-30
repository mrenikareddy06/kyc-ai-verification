from pydantic import BaseModel, Field
from typing import List, Optional


class DetectedFaceCount(BaseModel):
    document: int = 0
    selfie: int = 0


class FaceMatchThresholds(BaseModel):
    passed: int = 90
    warning: int = 70


class FaceMatchMeta(BaseModel):
    thresholds: FaceMatchThresholds = Field(default_factory=FaceMatchThresholds)
    processingTimeMs: int = 0


class FaceMatchRequest(BaseModel):
    """Request body for face match verification using pre-signed URLs."""
    documentImageUrl: str = Field(..., description="Pre-signed S3 URL for document image")
    selfieImageUrl: str = Field(..., description="Pre-signed S3 URL for selfie image")


class FaceMatchResult(BaseModel):
    """
    Face match result schema.
    
    Fields:
    - faceMatchScore: 0-100 confidence score
    - matchStatus: passed/warning/failed
    - detectedFaceCount: faces found in each image
    - imageQualityWarnings: quality issues detected
    - flaggedAnomalies: detection anomalies
    """
    faceMatchScore: float = Field(
        ..., 
        ge=0, 
        le=100, 
        description="Face match confidence score (0-100)"
    )
    matchStatus: str = Field(
        ..., 
        description="passed | warning | failed"
    )
    detectedFaceCount: DetectedFaceCount
    imageQualityWarnings: List[str] = Field(default_factory=list)
    flaggedAnomalies: List[str] = Field(default_factory=list)
    meta: FaceMatchMeta = Field(default_factory=FaceMatchMeta)


class FaceMatchError(BaseModel):
    """Error response for validation failures."""
    errorCode: str
    field: str
    message: str
