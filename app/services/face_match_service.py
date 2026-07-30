"""Face Match Service for URL-based verification."""
import logging
import tempfile
import time
import os
from typing import Dict, Tuple, Optional
import httpx

from app.pipelines.face_pipeline import compare_faces, detect_faces, check_image_quality
from app.utils.image_processing import load_image_rgb, resize_image
from app.schemas.face_match import (
    FaceMatchResult,
    DetectedFaceCount,
    FaceMatchMeta,
    FaceMatchThresholds,
)

logger = logging.getLogger(__name__)

THRESHOLD_PASS = 90
THRESHOLD_WARNING = 70

# URL download timeout
DOWNLOAD_TIMEOUT = 30.0


async def download_image_from_url(url: str, field_name: str) -> Tuple[str, Optional[str]]:
    """
    Download image from pre-signed URL to temp file.
    Returns: (temp_file_path, error_message or None)
    """
    try:
        async with httpx.AsyncClient(timeout=DOWNLOAD_TIMEOUT) as client:
            response = await client.get(url)
            response.raise_for_status()
            
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("image/"):
                return "", f"URL did not return an image (content-type: {content_type})"
            
            # Determine extension from content-type
            ext = ".jpg"
            if "png" in content_type:
                ext = ".png"
            elif "webp" in content_type:
                ext = ".webp"
            
            # Write to temp file
            temp_file = tempfile.NamedTemporaryFile(
                suffix=ext, 
                delete=False,
                prefix=f"facematch_{field_name}_"
            )
            temp_file.write(response.content)
            temp_file.close()
            
            return temp_file.name, None
            
    except httpx.TimeoutException:
        return "", f"Timeout downloading image from {field_name} URL"
    except httpx.HTTPStatusError as e:
        return "", f"HTTP {e.response.status_code} fetching {field_name} image"
    except Exception as e:
        return "", f"Failed to download {field_name} image: {str(e)}"


def count_faces_in_image(image_path: str) -> int:
    """Count number of faces detected in image."""
    try:
        image = load_image_rgb(image_path)
        image = resize_image(image, max_size=1024)
        faces = detect_faces(image)
        return len(faces)
    except Exception:
        return 0


def map_to_anomalies(validation_issues: list, doc_face_count: int, selfie_face_count: int) -> list:
    """
    Map internal validation issues to flaggedAnomalies format.
    """
    anomalies = []
    
    # Multiple faces
    if doc_face_count > 1:
        anomalies.append("MULTIPLE_FACES_DOCUMENT")
    if selfie_face_count > 1:
        anomalies.append("MULTIPLE_FACES_SELFIE")
    
    # No face
    if doc_face_count == 0:
        anomalies.append("NO_FACE_DOCUMENT")
    if selfie_face_count == 0:
        anomalies.append("NO_FACE_SELFIE")
    
    # Map other validation issues
    for issue in validation_issues:
        issue_lower = issue.lower()
        if "confidence" in issue_lower:
            if "document" in issue_lower:
                anomalies.append("LOW_DETECTION_CONFIDENCE_DOCUMENT")
            elif "selfie" in issue_lower:
                anomalies.append("LOW_DETECTION_CONFIDENCE_SELFIE")
        elif "small" in issue_lower or "size" in issue_lower:
            if "document" in issue_lower:
                anomalies.append("FACE_TOO_SMALL_DOCUMENT")
            elif "selfie" in issue_lower:
                anomalies.append("FACE_TOO_SMALL_SELFIE")
        elif "edge" in issue_lower:
            if "document" in issue_lower:
                anomalies.append("FACE_AT_EDGE_DOCUMENT")
            elif "selfie" in issue_lower:
                anomalies.append("FACE_AT_EDGE_SELFIE")
    
    # Deduplicate
    return list(set(anomalies))


def map_to_quality_warnings(quality_check: Dict) -> list:
    """
    Map internal quality check results to imageQualityWarnings format.
    """
    warnings = []
    
    for source in ["document", "selfie"]:
        source_quality = quality_check.get(source, {})
        issues = source_quality.get("issues", [])
        
        for issue in issues:
            issue_lower = issue.lower()
            if "blur" in issue_lower:
                warnings.append(f"BLURRY_{source.upper()}")
            elif "dark" in issue_lower:
                warnings.append(f"TOO_DARK_{source.upper()}")
            elif "bright" in issue_lower or "overexpos" in issue_lower:
                warnings.append(f"OVEREXPOSED_{source.upper()}")
            elif "resolution" in issue_lower or "small" in issue_lower:
                warnings.append(f"LOW_RESOLUTION_{source.upper()}")
    
    # Deduplicate
    return list(set(warnings))


def determine_match_status(score_100: float, anomalies: list) -> str:
    """
    Determine matchStatus based on thresholds:
    - Below 90 = warning or failed
    - Multiple faces = warning
    """
    # Hard fail conditions
    if "NO_FACE_DOCUMENT" in anomalies or "NO_FACE_SELFIE" in anomalies:
        return "failed"
    
    if score_100 >= THRESHOLD_PASS:
        # Even with high score, multiple faces = warning
        if any("MULTIPLE_FACES" in a for a in anomalies):
            return "warning"
        return "passed"
    elif score_100 >= THRESHOLD_WARNING:
        return "warning"
    else:
        return "failed"


async def process_face_match(
    document_url: str,
    selfie_url: str,
) -> Dict:
    """
    Main face match processing function.
    Downloads images from URLs, runs face comparison, returns structured result.
    
    Returns dict with either:
    - FaceMatchResult data (success)
    - Error dict with errorCode, field, message (failure)
    """
    start_time = time.time()
    temp_files = []
    
    try:
        # Download images
        doc_path, doc_error = await download_image_from_url(document_url, "document")
        if doc_error:
            return {
                "error": True,
                "errorCode": "INVALID_IMAGE_URL",
                "field": "documentImageUrl",
                "message": doc_error,
            }
        temp_files.append(doc_path)
        
        selfie_path, selfie_error = await download_image_from_url(selfie_url, "selfie")
        if selfie_error:
            return {
                "error": True,
                "errorCode": "INVALID_IMAGE_URL",
                "field": "selfieImageUrl",
                "message": selfie_error,
            }
        temp_files.append(selfie_path)
        
        # Count faces
        doc_face_count = count_faces_in_image(doc_path)
        selfie_face_count = count_faces_in_image(selfie_path)
        
        # Validation: No face
        if doc_face_count == 0:
            return {
                "error": True,
                "errorCode": "VALIDATION_ERROR",
                "field": "documentImageUrl",
                "message": "No face detected in document image",
            }
        
        if selfie_face_count == 0:
            return {
                "error": True,
                "errorCode": "VALIDATION_ERROR",
                "field": "selfieImageUrl",
                "message": "No face detected in selfie image",
            }
        
        # Run comparison
        face_result = compare_faces(doc_path, selfie_path)
        
        # Build response
        score_01 = face_result.get("score", 0.0)
        score_100 = round(score_01 * 100, 2)
        
        quality_warnings = map_to_quality_warnings(face_result.get("quality_check", {}))
        anomalies = map_to_anomalies(
            face_result.get("validation_issues", []),
            doc_face_count,
            selfie_face_count,
        )
        
        match_status = determine_match_status(score_100, anomalies)
        
        processing_time_ms = int((time.time() - start_time) * 1000)
        
        return {
            "error": False,
            "faceMatchScore": score_100,
            "matchStatus": match_status,
            "detectedFaceCount": {
                "document": doc_face_count,
                "selfie": selfie_face_count,
            },
            "imageQualityWarnings": quality_warnings,
            "flaggedAnomalies": anomalies,
            "meta": {
                "thresholds": {
                    "passed": THRESHOLD_PASS,
                    "warning": THRESHOLD_WARNING,
                },
                "processingTimeMs": processing_time_ms,
            },
        }
        
    finally:
        # Cleanup temp files
        for temp_file in temp_files:
            try:
                if temp_file and os.path.exists(temp_file):
                    os.remove(temp_file)
            except OSError:
                pass
