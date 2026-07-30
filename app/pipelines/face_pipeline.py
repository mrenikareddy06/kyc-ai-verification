import logging
import cv2
import numpy as np
from typing import Dict, List, Optional
from insightface.app import FaceAnalysis

from app.utils.image_processing import load_image_rgb, load_image_cv2, resize_image

logger = logging.getLogger(__name__)

# Singleton face analysis instance
_face_app: Optional[FaceAnalysis] = None

# Thresholds
MIN_DETECTION_CONFIDENCE = 0.80  # Reject faces detected with <80% confidence
MIN_FACE_SIZE = 40  # Minimum face width/height in pixels
BLUR_THRESHOLD = 50.0  # Laplacian variance below this = too blurry
DARK_THRESHOLD = 40.0  # Mean brightness below this = too dark
BRIGHT_THRESHOLD = 240.0  # Mean brightness above this = overexposed


def get_face_app() -> FaceAnalysis:
    """Get or create InsightFace app (singleton). Uses SCRFD + ArcFace buffalo_l."""
    global _face_app
    if _face_app is None:
        _face_app = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        _face_app.prepare(ctx_id=0, det_size=(640, 640))
        logger.info("InsightFace buffalo_l model loaded (SCRFD + ArcFace)")
    return _face_app


def detect_faces(image: np.ndarray) -> list:
    """Detect faces in image using SCRFD. Returns list of face objects."""
    app = get_face_app()
    faces = app.get(image)
    return faces


def check_image_quality(image_path: str) -> Dict:
    """
    Check if image is suitable for face recognition.
    Returns: {"passed": bool, "issues": [...], "sharpness": float, "brightness": float}
    """
    img = load_image_cv2(image_path)
    issues = []

    # Convert to grayscale for analysis
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Check blur (Laplacian variance)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    if sharpness < BLUR_THRESHOLD:
        issues.append(f"Image too blurry (sharpness={sharpness:.1f}, need>{BLUR_THRESHOLD})")

    # Check brightness
    brightness = gray.mean()
    if brightness < DARK_THRESHOLD:
        issues.append(f"Image too dark (brightness={brightness:.1f}, need>{DARK_THRESHOLD})")
    elif brightness > BRIGHT_THRESHOLD:
        issues.append(f"Image overexposed (brightness={brightness:.1f}, need<{BRIGHT_THRESHOLD})")

    # Check minimum resolution
    h, w = img.shape[:2]
    if min(h, w) < 100:
        issues.append(f"Image too small ({w}x{h}, need at least 100px)")

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "sharpness": round(sharpness, 1),
        "brightness": round(brightness, 1),
    }


def validate_face_detection(faces: list, image_shape: tuple, source: str = "image") -> Dict:
    """
    Validate detected faces for quality.
    Checks: confidence threshold, face size, single face requirement.

    Returns: {"valid": bool, "face": face_obj or None, "issues": [...], "face_count": int}
    """
    issues = []
    h, w = image_shape[:2]

    if len(faces) == 0:
        return {
            "valid": False,
            "face": None,
            "issues": [f"No face detected in {source}"],
            "face_count": 0,
        }

    if len(faces) > 1:
        issues.append(f"Multiple faces ({len(faces)}) detected in {source}")

    # Select largest face
    largest_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    # Check detection confidence
    det_score = largest_face.det_score
    if det_score < MIN_DETECTION_CONFIDENCE:
        issues.append(f"Low detection confidence in {source} ({det_score:.2f}, need>{MIN_DETECTION_CONFIDENCE})")

    # Check face size
    face_w = largest_face.bbox[2] - largest_face.bbox[0]
    face_h = largest_face.bbox[3] - largest_face.bbox[1]
    if face_w < MIN_FACE_SIZE or face_h < MIN_FACE_SIZE:
        issues.append(f"Face too small in {source} ({face_w:.0f}x{face_h:.0f}px, need>{MIN_FACE_SIZE})")

    # Check face is not at extreme edge (partial face)
    x1, y1, x2, y2 = largest_face.bbox
    if x1 < 2 or y1 < 2 or x2 > w - 2 or y2 > h - 2:
        issues.append(f"Face partially outside frame in {source}")

    valid = len(issues) == 0 or (len(issues) == 1 and "Multiple faces" in issues[0])

    return {
        "valid": valid,
        "face": largest_face if valid else None,
        "issues": issues,
        "face_count": len(faces),
        "det_score": round(float(det_score), 4),
    }


def cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """Compute cosine similarity between two embeddings."""
    dot = np.dot(embedding1, embedding2)
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(dot / (norm1 * norm2))


def compare_faces(document_path: str, selfie_path: str) -> Dict:
    """
    Full face comparison pipeline with quality checks:
    1. Check image quality (blur, brightness)
    2. Detect faces with confidence filtering
    3. Reject multi-face documents
    4. Extract embeddings from validated faces
    5. Compute cosine similarity

    Returns dict with:
        score, document_face_detected, selfie_face_detected,
        quality_check, validation_issues, det_scores
    """
    result = {
        "score": 0.0,
        "document_face_detected": False,
        "selfie_face_detected": False,
        "quality_check": {"document": {}, "selfie": {}},
        "validation_issues": [],
        "det_scores": {"document": 0.0, "selfie": 0.0},
    }

    try:
        # Step 1: Quality check
        selfie_quality = check_image_quality(selfie_path)
        doc_quality = check_image_quality(document_path)
        result["quality_check"]["selfie"] = selfie_quality
        result["quality_check"]["document"] = doc_quality

        if not selfie_quality["passed"]:
            result["validation_issues"].extend(selfie_quality["issues"])
            logger.warning(f"Selfie quality issues: {selfie_quality['issues']}")

        if not doc_quality["passed"]:
            result["validation_issues"].extend(doc_quality["issues"])
            logger.warning(f"Document quality issues: {doc_quality['issues']}")

        # Step 2: Load and resize
        doc_image = load_image_rgb(document_path)
        selfie_image = load_image_rgb(selfie_path)
        doc_image = resize_image(doc_image, max_size=1024)
        selfie_image = resize_image(selfie_image, max_size=1024)

        # Step 3: Detect faces
        doc_faces = detect_faces(doc_image)
        selfie_faces = detect_faces(selfie_image)

        doc_validation = validate_face_detection(doc_faces, doc_image.shape, "document")
        selfie_validation = validate_face_detection(selfie_faces, selfie_image.shape, "selfie")

        result["document_face_detected"] = doc_validation["valid"]
        result["selfie_face_detected"] = selfie_validation["valid"]
        result["validation_issues"].extend(doc_validation["issues"])
        result["validation_issues"].extend(selfie_validation["issues"])

        if "det_score" in doc_validation:
            result["det_scores"]["document"] = doc_validation["det_score"]
        if "det_score" in selfie_validation:
            result["det_scores"]["selfie"] = selfie_validation["det_score"]

        # Step 4: Extract embeddings
        if doc_validation["valid"] and selfie_validation["valid"]:
            doc_embedding = doc_validation["face"].normed_embedding
            selfie_embedding = selfie_validation["face"].normed_embedding

            similarity = cosine_similarity(doc_embedding, selfie_embedding)
            result["score"] = round(max(0.0, similarity), 4)

            logger.info(
                f"Face match: score={result['score']}, "
                f"doc_det={result['det_scores']['document']}, "
                f"selfie_det={result['det_scores']['selfie']}"
            )
        else:
            logger.warning(f"Face comparison skipped: {result['validation_issues']}")

    except Exception as e:
        logger.error(f"Face comparison error: {e}")

    return result


def get_face_bbox(image_path: str) -> Optional[list]:
    """Get bounding box of largest face in image. Returns [x1,y1,x2,y2] or None."""
    image = load_image_rgb(image_path)
    image = resize_image(image, max_size=1024)
    faces = detect_faces(image)
    if not faces:
        return None
    largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return largest.bbox.tolist()


