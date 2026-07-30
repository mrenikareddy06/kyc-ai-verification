import io
import logging
import numpy as np
import cv2
from PIL import Image
from PIL.ExifTags import TAGS
from typing import Dict

logger = logging.getLogger(__name__)


def error_level_analysis(image_path: str, quality: int = 90) -> float:
    """
    Perform Error Level Analysis (ELA) on an image.
    ELA detects regions that were saved at different quality levels,
    indicating potential tampering.

    Returns: ELA score (0.0 = clean, higher = more suspicious)
    """
    try:
        original = Image.open(image_path).convert("RGB")

        # Re-save at specified quality
        buffer = io.BytesIO()
        original.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        resaved = Image.open(buffer).convert("RGB")

        # Compute difference
        original_arr = np.array(original, dtype=np.float32)
        resaved_arr = np.array(resaved, dtype=np.float32)

        diff = np.abs(original_arr - resaved_arr)
        ela_score = diff.mean() / 255.0  # Normalize to [0, 1]

        # High ELA in uniform regions suggests manipulation
        # Typical clean images have ELA < 0.05
        return round(min(ela_score * 5, 1.0), 4)  # Scale up for sensitivity

    except Exception as e:
        logger.error(f"ELA analysis error: {e}")
        return 0.0


def analyze_exif(image_path: str) -> Dict:
    """
    Analyze EXIF metadata for suspicious indicators.
    Checks for:
    - Missing EXIF (common in screenshots/manipulated images)
    - Software editing tags
    - Inconsistent metadata
    """
    suspicious = False
    findings = []

    try:
        img = Image.open(image_path)
        exif_data = img._getexif()

        if exif_data is None:
            findings.append("No EXIF data found")
            suspicious = True
        else:
            exif_dict = {}
            for tag_id, value in exif_data.items():
                tag = TAGS.get(tag_id, tag_id)
                exif_dict[tag] = value

            # Check for editing software
            software_tags = ["Software", "ProcessingSoftware"]
            editing_software = [
                "photoshop", "gimp", "paint", "canva",
                "snapseed", "lightroom", "pixlr"
            ]

            for tag in software_tags:
                if tag in exif_dict:
                    sw = str(exif_dict[tag]).lower()
                    if any(editor in sw for editor in editing_software):
                        findings.append(f"Editing software detected: {exif_dict[tag]}")
                        suspicious = True

            # Check for missing camera info (common in fakes)
            if "Make" not in exif_dict and "Model" not in exif_dict:
                findings.append("No camera information in EXIF")
                suspicious = True

    except Exception as e:
        logger.warning(f"EXIF analysis error: {e}")
        findings.append("Could not read EXIF data")
        suspicious = True

    return {
        "suspicious": suspicious,
        "findings": findings,
    }


def detect_screenshot(image_path: str) -> bool:
    """
    Detect if image is a screenshot based on:
    - Uniform borders/status bars
    - Specific aspect ratios (phone screens)
    - Low color depth regions (UI elements)
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return False

        h, w = img.shape[:2]

        # Check for common screenshot aspect ratios
        ratio = h / w if w > 0 else 0
        phone_ratios = [2.16, 2.17, 1.78, 2.0, 2.165]  # Common phone screen ratios
        is_phone_ratio = any(abs(ratio - r) < 0.05 for r in phone_ratios)

        # Check top/bottom regions for uniform color (status/nav bars)
        top_region = img[:int(h * 0.05), :]
        bottom_region = img[int(h * 0.95):, :]

        top_std = np.std(top_region)
        bottom_std = np.std(bottom_region)

        # Low variance in edges suggests screenshot UI
        has_uniform_bars = top_std < 20 or bottom_std < 20

        # Check for exact pixel boundaries (screenshots have sharp edges)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        # Screenshots often have many sharp horizontal/vertical lines
        has_many_edges = edge_density > 0.15

        return is_phone_ratio and has_uniform_bars and has_many_edges

    except Exception as e:
        logger.error(f"Screenshot detection error: {e}")
        return False


def detect_copy_move_forgery(image_path: str, block_size: int = 16) -> Dict:
    """
    Detect copy-move forgery using block matching.
    Divides image into blocks and checks for duplicate regions
    which indicate a region was cloned to hide/alter content.

    Returns: {"detected": bool, "score": float}
    """
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return {"detected": False, "score": 0.0}

        h, w = img.shape
        if h < block_size * 4 or w < block_size * 4:
            return {"detected": False, "score": 0.0}

        # Downsample for performance
        scale = min(1.0, 512 / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale)
            h, w = img.shape

        # Extract blocks and compute DCT features
        blocks = []
        positions = []
        step = block_size // 2

        for y in range(0, h - block_size, step):
            for x in range(0, w - block_size, step):
                block = img[y:y + block_size, x:x + block_size].astype(np.float32)
                dct_block = cv2.dct(block)
                # Use top-left 4x4 DCT coefficients as feature
                feature = dct_block[:4, :4].flatten()
                blocks.append(feature)
                positions.append((x, y))

        if len(blocks) < 10:
            return {"detected": False, "score": 0.0}

        blocks = np.array(blocks)
        positions = np.array(positions)

        # Sort blocks lexicographically for efficient matching
        indices = np.lexsort(blocks.T)
        sorted_blocks = blocks[indices]
        sorted_positions = positions[indices]

        # Find similar adjacent blocks in sorted order
        duplicate_count = 0
        min_distance = block_size * 2  # Minimum spatial distance to be a "copy"

        for i in range(len(sorted_blocks) - 1):
            diff = np.abs(sorted_blocks[i] - sorted_blocks[i + 1]).sum()
            if diff < 10:  # Very similar blocks
                spatial_dist = np.sqrt(
                    (sorted_positions[i][0] - sorted_positions[i + 1][0]) ** 2 +
                    (sorted_positions[i][1] - sorted_positions[i + 1][1]) ** 2
                )
                if spatial_dist > min_distance:
                    duplicate_count += 1

        # Score based on ratio of duplicate blocks
        total_blocks = len(blocks)
        duplicate_ratio = duplicate_count / total_blocks if total_blocks > 0 else 0
        score = min(duplicate_ratio * 10, 1.0)  # Scale up

        return {
            "detected": score > 0.3,
            "score": round(score, 4),
        }

    except Exception as e:
        logger.error(f"Copy-move detection error: {e}")
        return {"detected": False, "score": 0.0}


def analyze_noise_consistency(image_path: str) -> Dict:
    """
    Analyze noise patterns for inconsistencies.
    Real photos have uniform noise from camera sensor.
    Manipulated images often have different noise levels in different regions.

    Returns: {"inconsistent": bool, "score": float, "noise_std": float}
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return {"inconsistent": False, "score": 0.0, "noise_std": 0.0}

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Extract noise using high-pass filter (Laplacian)
        noise = cv2.Laplacian(gray, cv2.CV_64F)

        # Divide image into grid regions and measure noise in each
        grid_size = 4
        region_h = h // grid_size
        region_w = w // grid_size
        noise_levels = []

        for gy in range(grid_size):
            for gx in range(grid_size):
                region = noise[
                    gy * region_h:(gy + 1) * region_h,
                    gx * region_w:(gx + 1) * region_w
                ]
                noise_levels.append(np.std(region))

        noise_levels = np.array(noise_levels)
        mean_noise = noise_levels.mean()
        noise_variance = noise_levels.std()

        # High variance in noise levels across regions suggests manipulation
        # Normalized coefficient of variation
        cv_score = (noise_variance / mean_noise) if mean_noise > 0 else 0

        # Score: higher = more suspicious
        score = min(cv_score * 2, 1.0)
        inconsistent = score > 0.4

        return {
            "inconsistent": inconsistent,
            "score": round(score, 4),
            "noise_std": round(float(noise_variance), 4),
        }

    except Exception as e:
        logger.error(f"Noise analysis error: {e}")
        return {"inconsistent": False, "score": 0.0, "noise_std": 0.0}


def validate_document_template(image_path: str) -> Dict:
    """
    Template-based validation for Aadhaar and PAN cards.
    Checks structural properties that genuine documents should have:
    - Expected aspect ratio
    - Color distribution matching known templates
    - Presence of expected structural elements (logos, borders)

    Returns: {"valid_template": bool, "doc_type": str, "score": float}
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return {"valid_template": False, "doc_type": "unknown", "score": 0.0}

        h, w = img.shape[:2]
        aspect_ratio = w / h if h > 0 else 0

        score = 0.0
        doc_type = "unknown"

        # Standard ID card aspect ratios (CR80 card = 85.6 x 53.98 mm = 1.586)
        # Aadhaar: ~1.58 (standard card)
        # PAN: ~1.58 (standard card)
        card_ratio = 1.586
        ratio_tolerance = 0.3

        is_landscape = aspect_ratio > 1.0
        effective_ratio = aspect_ratio if is_landscape else (1.0 / aspect_ratio if aspect_ratio > 0 else 0)

        if abs(effective_ratio - card_ratio) < ratio_tolerance:
            score += 0.3

        # Color analysis for known templates
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Aadhaar: Has orange/saffron header region and blue UID logo
        # Check top 20% for orange/red tones
        top_region = hsv[:int(h * 0.2), :]
        orange_mask = cv2.inRange(top_region, (5, 50, 50), (25, 255, 255))
        orange_ratio = np.sum(orange_mask > 0) / orange_mask.size

        # PAN: Has blue header with "Income Tax Department"
        blue_mask = cv2.inRange(top_region, (100, 50, 50), (130, 255, 255))
        blue_ratio = np.sum(blue_mask > 0) / blue_mask.size

        if orange_ratio > 0.05:
            doc_type = "aadhaar"
            score += 0.3
        elif blue_ratio > 0.05:
            doc_type = "pan"
            score += 0.3

        # Check for text density (documents have significant text)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        text_density = np.sum(binary > 0) / binary.size

        if 0.05 < text_density < 0.5:
            score += 0.2

        # Check for horizontal line structures (separator lines in documents)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=w * 0.3, maxLineGap=10)
        if lines is not None and len(lines) >= 2:
            score += 0.2

        return {
            "valid_template": score >= 0.5,
            "doc_type": doc_type,
            "score": round(min(score, 1.0), 4),
        }

    except Exception as e:
        logger.error(f"Template validation error: {e}")
        return {"valid_template": False, "doc_type": "unknown", "score": 0.0}


def run_fraud_checks(image_path: str) -> Dict:
    """
    Run all fraud detection checks on a document image.
    """
    # ELA
    ela_score = error_level_analysis(image_path)

    # EXIF
    exif_result = analyze_exif(image_path)
    exif_suspicious = exif_result["suspicious"]

    # Screenshot detection
    is_screenshot = detect_screenshot(image_path)

    # Copy-move forgery
    copy_move = detect_copy_move_forgery(image_path)

    # Noise consistency
    noise = analyze_noise_consistency(image_path)

    # Template validation
    template = validate_document_template(image_path)

    # Composite fraud score (weighted)
    fraud_score = 0.0
    fraud_score += ela_score * 0.30
    fraud_score += (0.10 if exif_suspicious else 0.0)
    fraud_score += (0.15 if is_screenshot else 0.0)
    fraud_score += copy_move["score"] * 0.20
    fraud_score += noise["score"] * 0.15
    # Valid template reduces fraud score
    if template["valid_template"]:
        fraud_score -= 0.10
    fraud_score = round(max(0.0, min(fraud_score, 1.0)), 4)

    return {
        "ela_score": ela_score,
        "exif_suspicious": exif_suspicious,
        "is_screenshot": is_screenshot,
        "copy_move_detected": copy_move["detected"],
        "copy_move_score": copy_move["score"],
        "noise_inconsistent": noise["inconsistent"],
        "noise_score": noise["score"],
        "template_valid": template["valid_template"],
        "template_doc_type": template["doc_type"],
        "fraud_score": fraud_score,
    }
