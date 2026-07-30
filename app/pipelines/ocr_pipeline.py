import re
import logging
from typing import Dict, Optional
import cv2
import numpy as np
import easyocr

logger = logging.getLogger(__name__)

# Singleton OCR instance
_ocr_instance: Optional[easyocr.Reader] = None

# Words to ignore when looking for names
IGNORE_WORDS = {
    "government", "india", "aadhaar", "female", "male", "dob",
    "address", "name", "naam", "uid", "enrolment", "vid",
    "unique", "identification", "authority", "income", "tax",
    "department", "permanent", "account", "number", "card",
}

# Known Indian states and cities for address validation
INDIAN_STATES = {
    "andhra pradesh", "arunachal pradesh", "assam", "bihar", "chhattisgarh",
    "goa", "gujarat", "haryana", "himachal pradesh", "jharkhand", "karnataka",
    "kerala", "madhya pradesh", "maharashtra", "manipur", "meghalaya",
    "mizoram", "nagaland", "odisha", "punjab", "rajasthan", "sikkim",
    "tamil nadu", "telangana", "tripura", "uttar pradesh", "uttarakhand",
    "west bengal", "delhi", "jammu", "kashmir", "ladakh",
}

INDIAN_CITIES = {
    "mumbai", "delhi", "bangalore", "bengaluru", "hyderabad", "ahmedabad",
    "chennai", "kolkata", "pune", "jaipur", "lucknow", "kanpur", "nagpur",
    "indore", "thane", "bhopal", "visakhapatnam", "vizag", "patna",
    "vadodara", "ghaziabad", "ludhiana", "agra", "nashik", "faridabad",
    "meerut", "rajkot", "varanasi", "srinagar", "aurangabad", "dhanbad",
    "amritsar", "allahabad", "ranchi", "coimbatore", "jabalpur", "gwalior",
    "vijayawada", "jodhpur", "madurai", "raipur", "kochi", "chandigarh",
    "guwahati", "solapur", "noida", "gurugram", "gurgaon", "secunderabad",
}


def get_ocr_engine() -> easyocr.Reader:
    """Get or create EasyOCR Reader instance (singleton)."""
    global _ocr_instance
    if _ocr_instance is None:
        _ocr_instance = easyocr.Reader(["en"], gpu=False)
        logger.info("EasyOCR engine loaded (English)")
    return _ocr_instance


def deskew_image(image: np.ndarray) -> np.ndarray:
    """
    Auto-rotate/deskew document image.
    Detects text angle and corrects rotation.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    
    # Detect edges
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    # Detect lines using Hough transform
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=10)
    
    if lines is None or len(lines) == 0:
        return image
    
    # Calculate angles of detected lines
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 - x1 != 0:
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            # Only consider near-horizontal lines (likely text lines)
            if abs(angle) < 45:
                angles.append(angle)
    
    if not angles:
        return image
    
    # Use median angle to avoid outliers
    median_angle = np.median(angles)
    
    # Only correct if angle is significant but not too large
    if abs(median_angle) < 0.5 or abs(median_angle) > 15:
        return image
    
    # Rotate image
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(image, rotation_matrix, (w, h), 
                              flags=cv2.INTER_CUBIC, 
                              borderMode=cv2.BORDER_REPLICATE)
    
    return rotated


def preprocess_document(image_path: str) -> np.ndarray:
    """
    Preprocess document image for better OCR accuracy.
    - Auto-deskew (straighten rotated documents)
    - Convert to grayscale
    - Denoise
    - Adaptive threshold
    - Upscale 2x
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot load image: {image_path}")

    # Auto-deskew first
    img = deskew_image(img)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=10)
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    # Upscale for better small-text recognition
    scaled = cv2.resize(thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return scaled


def detect_document_type(text: str) -> str:
    """
    Detect if document is Aadhaar or PAN card based on content.
    Returns: 'pan' or 'aadhaar'
    """
    text_lower = text.lower()
    
    # PAN card indicators
    pan_indicators = [
        "income tax",
        "permanent account number",
        "govt. of india",
        "govt of india"
    ]
    
    # Aadhaar indicators
    aadhaar_indicators = [
        "unique identification",
        "aadhaar",
        "uidai",
        "enrolment"
    ]
    
    pan_score = sum(1 for indicator in pan_indicators if indicator in text_lower)
    aadhaar_score = sum(1 for indicator in aadhaar_indicators if indicator in text_lower)
    
    # Also check for PAN number format (more reliable)
    if re.search(r'\b[A-Z]{5}\d{4}[A-Z]\b', text.upper()):
        pan_score += 2
    
    # Check for Aadhaar number format
    if re.search(r'\b\d{4}\s?\d{4}\s?\d{4}\b', text):
        aadhaar_score += 2
    
    return 'pan' if pan_score > aadhaar_score else 'aadhaar'


def extract_pan_fields(detections: list, full_text: str) -> Dict:
    """
    Extract fields specific to PAN card layout.
    PAN card layout (top to bottom):
    - INCOME TAX DEPARTMENT header
    - GOVT. OF INDIA
    - Photo on left, name on right
    - Father's name
    - DOB
    - PAN number at bottom
    """
    # Extract PAN number (most reliable)
    pan_match = re.search(r'\b([A-Z]{5}\d{4}[A-Z])\b', full_text.upper())
    pan_number = pan_match.group(1) if pan_match else None
    
    # Extract DOB
    dob = _extract_dob(full_text)
    
    # For PAN cards, name is typically after "Name" or the first proper name
    # that appears after header lines
    name = None
    father_name = None
    
    # Skip header lines and find name candidates
    header_keywords = ['income', 'tax', 'department', 'govt', 'india', 'permanent', 'account']
    name_candidates = []
    
    for det in detections:
        text = det["text"].strip()
        text_lower = text.lower()
        
        # Skip headers and labels
        if any(kw in text_lower for kw in header_keywords):
            continue
        if text_lower in ['name', 'father', "father's name", 'date of birth', 'dob']:
            continue
        
        # Skip if it's a date or PAN number
        if re.match(r'^\d{2}[/-]\d{2}[/-]\d{4}$', text):
            continue
        if re.match(r'^[A-Z]{5}\d{4}[A-Z]$', text.upper()):
            continue
        
        # Check if it looks like a name (mostly letters, reasonable length)
        if len(text) >= 3 and sum(c.isalpha() or c.isspace() for c in text) > len(text) * 0.8:
            name_candidates.append(text)
    
    # First valid candidate is usually the cardholder name
    # Second is usually father's name
    if len(name_candidates) >= 1:
        name = _clean_name(name_candidates[0])
    if len(name_candidates) >= 2:
        father_name = _clean_name(name_candidates[1])
    
    return {
        "name": name,
        "father_name": father_name,
        "dob": dob,
        "document_number": pan_number,
        "address": None,  # PAN cards don't have address
        "pincode": None,
        "document_type": "pan"
    }


def extract_ocr_fields(image_path: str) -> Dict:
    """
    Run OCR on document image and extract structured fields.
    Uses spatial-aware extraction: groups text by Y-position to understand
    document layout (header/name/DOB/address/number regions).
    """
    ocr = get_ocr_engine()

    # Run OCR on preprocessed image
    try:
        preprocessed = preprocess_document(image_path)
        result = ocr.readtext(preprocessed)
    except Exception as e:
        logger.warning(f"Preprocessed OCR failed ({e}), trying raw image")
        result = ocr.readtext(image_path)

    if not result:
        return {
            "name": None,
            "dob": None,
            "document_number": None,
            "address": None,
            "pincode": None,
            "confidence": 0.0,
            "raw_text": "",
        }

    # Parse detections with spatial info
    # EasyOCR returns: [(bbox, text, confidence), ...]
    # bbox is [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    detections = []
    for det in result:
        bbox = det[0]
        text = det[1].strip()
        conf = det[2]
        if text:
            y_center = (bbox[0][1] + bbox[2][1]) / 2
            detections.append({
                "text": text,
                "confidence": conf,
                "y_center": y_center,
                "bbox": bbox,
            })

    # Sort by vertical position
    detections.sort(key=lambda d: d["y_center"])

    # Build flat text and confidence lists
    lines = [d["text"] for d in detections]
    confidences = [d["confidence"] for d in detections]
    full_text = "\n".join(lines)
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    # Detect document type and use appropriate extraction
    doc_type = detect_document_type(full_text)
    
    if doc_type == 'pan':
        # Use PAN-specific extraction
        pan_result = extract_pan_fields(detections, full_text)
        pan_result["confidence"] = round(avg_confidence, 3)
        pan_result["raw_text"] = full_text[:500]
        logger.info(f"PAN OCR extracted: name={pan_result['name']}, doc_num={pan_result['document_number']}")
        return pan_result

    # Aadhaar extraction (default)
    name_result = _extract_name_spatial(detections)
    dob_result = _extract_dob(full_text)
    doc_number_result = _extract_document_number(full_text)
    address_result = _extract_address_spatial(detections)
    pincode_result = _extract_pincode(full_text)

    # Confidence blending: 40% field extraction + 60% OCR engine
    field_confidence = _compute_field_confidence(
        name_result, dob_result, doc_number_result, address_result, pincode_result
    )
    blended_confidence = (field_confidence * 0.4) + (avg_confidence * 0.6)
    penalties = _validate_fields(name_result, doc_number_result, dob_result)
    adjusted_confidence = max(0.0, blended_confidence - penalties)

    extracted = {
        "name": name_result,
        "dob": dob_result,
        "document_number": doc_number_result,
        "address": address_result,
        "pincode": pincode_result,
        "confidence": round(adjusted_confidence, 3),
        "raw_text": full_text[:500],
    }

    logger.info(f"OCR extracted: name={name_result}, doc_num={doc_number_result}, confidence={adjusted_confidence:.3f}")
    return extracted


def _compute_field_confidence(
    name: Optional[str], dob: Optional[str], doc_number: Optional[str],
    address: Optional[str], pincode: Optional[str]
) -> float:
    """Compute confidence based on extracted fields (each weighted)."""
    score = 0.0

    # Name: 25% weight
    if name and len(name) > 3 and len(name.split()) >= 2:
        score += 0.25
    elif name and len(name) > 2:
        score += 0.15

    # DOB: 20% weight
    if dob:
        score += 0.20

    # Document number: 30% weight (most important)
    if doc_number:
        if doc_number.isdigit() and len(doc_number) == 12:
            score += 0.30  # Valid Aadhaar
        elif re.match(r"^[A-Z]{5}\d{4}[A-Z]$", doc_number):
            score += 0.30  # Valid PAN
        else:
            score += 0.15  # Some number found

    # Address: 15% weight
    if address and len(address) > 10:
        score += 0.15
    elif address:
        score += 0.08

    # Pincode: 10% weight
    if pincode and len(pincode) == 6:
        score += 0.10

    return score


def _validate_fields(name: Optional[str], doc_number: Optional[str], dob: Optional[str]) -> float:
    """
    Sanity validation - returns penalty score (0.0 = clean, higher = suspicious).
    """
    penalties = 0.0

    # Name validation
    if name:
        if len(name) < 3:
            penalties += 0.05
        if any(c.isdigit() for c in name):
            penalties += 0.05
    else:
        penalties += 0.08  # No name found

    # Document number validation
    if doc_number:
        if doc_number.isdigit() and len(doc_number) != 12:
            penalties += 0.1
        elif not doc_number.isdigit():
            pan_pattern = r"^[A-Z]{5}\d{4}[A-Z]$"
            if not re.match(pan_pattern, doc_number):
                penalties += 0.1
    else:
        penalties += 0.1  # No document number found

    # DOB validation
    if not dob:
        penalties += 0.05

    return min(penalties, 0.3)  # Cap penalty lower (was 0.5)


def _extract_name_spatial(detections: list) -> Optional[str]:
    """
    Extract name using spatial position awareness.
    Strategy:
    1. Find "Name" label position
    2. Look for the next English text at similar or lower Y position
    3. Fallback: find the best candidate that looks like a name
    """
    # Strategy 1: Find text near "Name" label
    name_label_y = None
    for det in detections:
        lower = det["text"].lower()
        if "name" in lower or "naam" in lower:
            name_label_y = det["y_center"]
            # Check if name is on same line (after colon)
            if ":" in det["text"]:
                after_colon = det["text"].split(":", 1)[1].strip()
                if after_colon and len(after_colon) > 2 and _is_english(after_colon):
                    return _clean_name(after_colon)
            break

    # Look for name candidates after the label
    if name_label_y is not None:
        candidates = []
        for det in detections:
            if det["y_center"] <= name_label_y:
                continue
            # Stop if we've gone too far down (more than 15% of document height)
            if det["y_center"] > name_label_y * 1.5:
                break
            text = det["text"].strip()
            if _is_valid_name_candidate(text):
                candidates.append((text, det["confidence"]))

        if candidates:
            # Pick highest confidence English name
            candidates.sort(key=lambda x: x[1], reverse=True)
            return _clean_name(candidates[0][0])

    # Strategy 2: Fallback - find best name-like text in entire document
    all_candidates = []
    for det in detections:
        text = det["text"].strip()
        if _is_valid_name_candidate(text):
            # Score: confidence + bonus for 2+ words + bonus for typical name length
            score = det["confidence"]
            words = text.split()
            if len(words) >= 2:
                score += 0.2
            if 5 < len(text) < 30:
                score += 0.1
            all_candidates.append((text, score))

    if all_candidates:
        all_candidates.sort(key=lambda x: x[1], reverse=True)
        return _clean_name(all_candidates[0][0])

    return None


def _is_valid_name_candidate(text: str) -> bool:
    """Check if text looks like a person's name."""
    if not text or len(text) < 3:
        return False
    if any(c.isdigit() for c in text):
        return False
    if not _is_english(text):
        return False
    # Skip known non-name words
    lower_words = set(text.lower().split())
    if lower_words & IGNORE_WORDS:
        return False
    # Must have at least some alphabetic content
    alpha_ratio = sum(1 for c in text if c.isalpha()) / len(text)
    return alpha_ratio > 0.7


def _is_english(text: str) -> bool:
    """Check if text is primarily English (Latin characters)."""
    latin_chars = sum(1 for c in text if c.isascii() and c.isalpha())
    total_alpha = sum(1 for c in text if c.isalpha())
    if total_alpha == 0:
        return False
    return (latin_chars / total_alpha) > 0.7


def _clean_name(name: str) -> str:
    """Clean extracted name."""
    # Remove non-alphabetic characters except spaces
    name = re.sub(r"[^a-zA-Z\s]", "", name)
    return " ".join(name.split()).title()


def _extract_dob(text: str) -> Optional[str]:
    """Extract date of birth."""
    # Pattern: DD/MM/YYYY or DD-MM-YYYY
    dob_patterns = [
        r"(\d{2}[/-]\d{2}[/-]\d{4})",
        r"(\d{4}[/-]\d{2}[/-]\d{2})",
        r"(\d{2}\.\d{2}\.\d{4})",
    ]
    for pattern in dob_patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return None


def _extract_document_number(text: str) -> Optional[str]:
    """Extract Aadhaar or PAN number."""
    # Normalize: remove newlines and extra spaces between digits
    # This handles cases where Aadhaar is split across lines like "9874\n5632\n1098"
    normalized = re.sub(r'(\d)[\s\n]+(\d)', r'\1\2', text)

    # Aadhaar: 12 digits (possibly with spaces)
    aadhaar_pattern = r"\b(\d{4}\s?\d{4}\s?\d{4})\b"
    match = re.search(aadhaar_pattern, normalized)
    if match:
        candidate = match.group(1).replace(" ", "")
        # Reject if it contains a date substring (e.g., 19952505 from DOB)
        if not _contains_date_fragment(candidate):
            return candidate

    # Find 4-digit groups, excluding those that appear in dates (year or DD/MM parts)
    # First, identify date-related 4-digit groups to exclude
    date_digits = set()
    date_matches = re.findall(r'(\d{2})[/-](\d{2})[/-](\d{4})', text)
    for d, m, y in date_matches:
        date_digits.add(y)
        date_digits.add(d + m)

    # Find all 4-digit groups that are NOT part of dates
    four_digit_groups = []
    for match in re.finditer(r"\b(\d{4})\b", text):
        group = match.group(1)
        # Skip if this 4-digit group is part of a date (year like 1995, 2026)
        if group in date_digits:
            continue
        if re.match(r'^(19|20)\d{2}$', group):
            # Likely a year - skip unless there are 3+ consecutive non-year groups
            continue
        four_digit_groups.append(group)

    if len(four_digit_groups) >= 3:
        # Combine consecutive 4-digit groups to form 12-digit Aadhaar
        for i in range(len(four_digit_groups) - 2):
            candidate = four_digit_groups[i] + four_digit_groups[i+1] + four_digit_groups[i+2]
            if len(candidate) == 12:
                return candidate

    # PAN: XXXXX0000X format
    pan_pattern = r"\b([A-Z]{5}\d{4}[A-Z])\b"
    match = re.search(pan_pattern, text.upper())
    if match:
        return match.group(1)

    return None


def _contains_date_fragment(number: str) -> bool:
    """Check if a 12-digit number likely contains embedded date parts."""
    # If it starts with 19xx or 20xx, it probably absorbed a year
    if re.match(r'^(19|20)\d{2}', number):
        return True
    return False


def _extract_address_spatial(detections: list) -> Optional[str]:
    """
    Extract address using spatial position awareness.
    Finds "Address" label, then collects text below it until next section.
    """
    address_keywords = ["address", "s/o", "d/o", "w/o", "c/o"]
    address_label_y = None

    # Find address label position
    for det in detections:
        lower = det["text"].lower()
        if any(kw in lower for kw in address_keywords):
            address_label_y = det["y_center"]
            break

    if address_label_y is None:
        # Fallback to non-spatial extraction
        lines = [d["text"] for d in detections]
        return _extract_address_fallback(lines)

    # Collect address lines below the label
    address_parts = []
    stop_keywords = ["pin", "mobile", "phone", "aadhaar", "dob", "name"]

    for det in detections:
        if det["y_center"] <= address_label_y:
            continue
        text = det["text"].strip()
        lower = text.lower()

        # Stop at next section
        if any(kw in lower for kw in stop_keywords):
            break
        # Stop after collecting enough
        if len(address_parts) >= 5:
            break

        # Only keep text with useful address content
        if text and _has_useful_address_chars(text):
            address_parts.append(text)

    if not address_parts:
        return None

    # Clean and format
    address = _clean_address(address_parts)
    return address if len(address) > 5 else None


def _extract_address_fallback(lines: list) -> Optional[str]:
    """Fallback address extraction without spatial info."""
    address_keywords = ["address", "s/o", "d/o", "w/o", "c/o"]
    address_lines = []
    capturing = False

    for line in lines:
        lower = line.lower()
        if any(kw in lower for kw in address_keywords):
            capturing = True
            if ":" in line:
                addr_part = line.split(":", 1)[1].strip()
                if addr_part:
                    address_lines.append(addr_part)
            continue

        if capturing:
            if len(address_lines) >= 4:
                break
            if any(kw in lower for kw in ["pin", "mobile", "phone", "aadhaar", "dob"]):
                break
            cleaned = line.strip()
            if cleaned and _has_useful_address_chars(cleaned):
                address_lines.append(cleaned)

    if not address_lines:
        return None
    address = _clean_address(address_lines)
    return address if len(address) > 5 else None


def _clean_address(parts: list) -> str:
    """
    Clean and reconstruct address from raw parts.
    Filters garbled text, keeps meaningful address tokens.
    """
    cleaned_parts = []
    for part in parts:
        # Remove non-ASCII
        clean = re.sub(r'[^\x20-\x7E]', '', part)
        # Remove single random characters surrounded by spaces
        clean = re.sub(r'\b[a-zA-Z]\b', '', clean)
        # Remove garbage tokens (less than 2 chars or mostly special chars)
        tokens = clean.split()
        good_tokens = []
        for token in tokens:
            # Keep numbers (house no, pincode)
            if re.match(r'^\d+[.,/-]?$', token):
                good_tokens.append(token)
            # Keep if it's a recognizable word (3+ chars, mostly letters)
            elif len(token) >= 2 and sum(c.isalpha() for c in token) >= len(token) * 0.6:
                good_tokens.append(token)
            # Keep common address punctuation
            elif token in [',', '.', '-', '/', 'H.No.', 'S/O', 'D/O', 'W/O', 'C/O']:
                good_tokens.append(token)
        if good_tokens:
            cleaned_parts.append(" ".join(good_tokens))

    if not cleaned_parts:
        return ""

    # Join and clean up
    address = ", ".join(cleaned_parts)
    # Collapse duplicate commas/spaces
    address = re.sub(r'[,\s]{2,}', ', ', address).strip(', ')
    # Remove duplicate pincode mentions
    pincodes = re.findall(r'\b[1-9]\d{5}\b', address)
    if len(pincodes) > 1:
        # Keep only the last occurrence (address end)
        for pin in pincodes[:-1]:
            address = address.replace(pin, '', 1)
        address = re.sub(r'[,\s]{2,}', ', ', address).strip(', ')

    # Try to append recognized state/city if found in raw text
    address_lower = address.lower()
    for state in INDIAN_STATES:
        if state in address_lower:
            break
    else:
        # Check if state is in original parts but was filtered
        all_text = " ".join(parts).lower()
        for state in INDIAN_STATES:
            if state in all_text and state not in address_lower:
                address += f", {state.title()}"
                break

    return address


def _has_useful_address_chars(text: str) -> bool:
    """Check if text has useful address content (digits, Latin chars)."""
    useful = sum(1 for c in text if c.isascii() and (c.isalnum() or c in '.,/-'))
    return useful > len(text) * 0.3


def _extract_pincode(text: str) -> Optional[str]:
    """Extract 6-digit Indian pincode."""
    # Indian pincodes start with 1-9
    pin_pattern = r"\b([1-9]\d{5})\b"
    matches = re.findall(pin_pattern, text)
    # Return last match (usually pincode is at end of address)
    if matches:
        return matches[-1]
    return None
