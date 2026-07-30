# Aarna KYC - Technical Research Document

In-depth technical analysis of the Face Match Agent / KYC verification system.

---

## Table of Contents
1. [System Overview](#1-system-overview)
2. [Algorithms Deep Dive](#2-algorithms-deep-dive)
3. [Model Specifications](#3-model-specifications)
4. [Threshold Reference](#4-threshold-reference)
5. [Mathematical Formulas](#5-mathematical-formulas)
6. [Data Flow Architecture](#6-data-flow-architecture)
7. [Current Limitations](#7-current-limitations)
8. [Configuration Reference](#8-configuration-reference)
9. [Performance Characteristics](#9-performance-characteristics)
10. [API Reference](#10-api-reference)
11. [Open Source Licenses](#11-open-source-licenses)

---

## 1. System Overview

### What This System Does
Aarna KYC is an AI-powered identity verification system that:
1. **Extracts data** from ID documents (Aadhaar/PAN) using OCR
2. **Matches faces** between document photo and live selfie
3. **Detects liveness** to prevent spoofing attacks
4. **Detects fraud** in document images (tampering, screenshots)
5. **Computes risk scores** and makes approve/review/reject decisions

### Technology Stack
| Component | Technology | Purpose |
|-----------|-----------|---------|
| Backend Framework | FastAPI 0.115 | Async REST API |
| Web Server | Uvicorn | ASGI server |
| Database | MongoDB 7 (Motor) | Store KYC records |
| Face Detection | InsightFace SCRFD | Find faces in images |
| Face Recognition | InsightFace ArcFace | 512D face embeddings |
| OCR | EasyOCR | Text extraction |
| Liveness Detection | Heuristic-based | Anti-spoofing |
| Image Processing | OpenCV, Pillow | Preprocessing |
| Deep Learning | ONNX Runtime | Model inference |

---

## 2. Algorithms Deep Dive

### 2.1 Face Detection: SCRFD

**SCRFD (Sample and Computation Redistribution for Efficient Face Detection)**

- Part of InsightFace buffalo_l model pack
- Single-stage anchor-free face detector
- Optimized for speed and accuracy balance

**Configuration:**
```python
det_size = (640, 640)  # Detection input size
MIN_DETECTION_CONFIDENCE = 0.80  # 80% confidence threshold
MIN_FACE_SIZE = 40  # Minimum 40px face width/height
```

**Output per face:**
- `bbox`: [x1, y1, x2, y2] bounding box coordinates
- `det_score`: Detection confidence (0.0-1.0)
- `kps`: 5-point facial landmarks (eyes, nose, mouth corners)
- `normed_embedding`: 512D normalized face embedding

**Quality Validations:**
- Face not at image edge (x1 > 2, y1 > 2, x2 < w-2, y2 < h-2)
- Face size >= 40px in both dimensions
- Detection confidence >= 0.80

---

### 2.2 Face Recognition: ArcFace

**ArcFace (Additive Angular Margin Loss)**

- State-of-the-art face recognition model
- Produces 512-dimensional L2-normalized embeddings
- Training uses angular margin penalty for better discrimination

**How it works:**
1. Face is aligned using 5-point landmarks
2. Aligned face (112x112) fed through ResNet backbone
3. Output: 512-dimensional vector, L2-normalized (||v|| = 1)

**Similarity Calculation:**
```python
def cosine_similarity(emb1, emb2):
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
```

Since embeddings are L2-normalized, this simplifies to:
```python
similarity = np.dot(emb1, emb2)  # Range: [0, 1]
```

---

### 2.3 Liveness Detection (Heuristic-Based)

The system uses a **4-factor heuristic analysis** when model weights aren't available:

#### Factor 1: Laplacian Sharpness (Blur Detection)
```python
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
variance = cv2.Laplacian(gray, cv2.CV_64F).var()
# variance > 50: sharp (likely real)
# variance < 20: blurry (likely printed/screen)
```

**Scoring:**
- variance > 50: +0.30 points
- variance > 20: +0.20 points
- variance > 5: +0.10 points

#### Factor 2: Color Saturation (Skin Detection)
```python
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
saturation = hsv[:, :, 1].mean()
# Real skin: saturation 20-160
# Printed/screen: often outside this range
```

**Scoring:**
- 20 < saturation < 160: +0.25 points
- saturation > 5: +0.10 points

#### Factor 3: High-Frequency Content (Texture Analysis)
```python
f_transform = np.fft.fft2(gray)
magnitude = np.abs(f_transform)
high_freq_ratio = (magnitude > mean(magnitude)).sum() / total_pixels
# Real faces have rich texture (high ratio)
```

**Scoring:**
- ratio > 0.20: +0.25 points
- ratio > 0.10: +0.15 points

#### Factor 4: Color Channel Variance
```python
r_std, g_std, b_std = image[:,:,0].std(), image[:,:,1].std(), image[:,:,2].std()
color_variance = mean([r_std, g_std, b_std])
# Real skin has natural color variation
```

**Scoring:**
- variance > 30: +0.20 points
- variance > 15: +0.10 points

**Final Liveness Score:** sum of all factors, capped at 1.0

---

### 2.4 OCR Pipeline (EasyOCR)

#### Preprocessing Steps:

**1. Auto-Deskew using Hough Transform:**
```python
edges = cv2.Canny(gray, 50, 150)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100)
angles = [np.arctan2(y2-y1, x2-x1) for line in lines]
median_angle = np.median(angles)
# Rotate image to correct skew
```

**2. Adaptive Thresholding:**
```python
gray = cv2.fastNlMeansDenoising(gray, h=10)
thresh = cv2.adaptiveThreshold(
    gray, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    blockSize=31, C=11
)
```

**3. 2x Upscaling:**
```python
upscaled = cv2.resize(thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
```

#### Field Extraction Logic:

**Name Extraction:**
1. Find "Name" label Y-coordinate
2. Look for text at similar/lower Y position
3. Filter: length > 3, mostly alphabetic, not in IGNORE_WORDS
4. Select highest confidence candidate

**Document Number Patterns:**
```python
# Aadhaar: 12 digits (may have spaces)
aadhaar_pattern = r'\d{4}\s?\d{4}\s?\d{4}'

# PAN: 5 letters + 4 digits + 1 letter
pan_pattern = r'[A-Z]{5}\d{4}[A-Z]'
```

**DOB Patterns:**
```python
patterns = [
    r'\d{2}[/-]\d{2}[/-]\d{4}',  # DD/MM/YYYY
    r'\d{4}[/-]\d{2}[/-]\d{2}',  # YYYY/MM/DD
]
```

---

### 2.5 Fraud Detection Techniques

#### A. Error Level Analysis (ELA)
Detects JPEG recompression artifacts from image manipulation.

```python
def error_level_analysis(image_path):
    original = load_image(image_path)
    # Save at 90% quality
    resaved = save_jpeg(original, quality=90)
    resaved = load_image(resaved)
    # Compute difference
    diff = np.abs(original.astype(float) - resaved.astype(float))
    ela_score = diff.mean() / 255.0 * 5
    return min(ela_score, 1.0)
```

**Interpretation:**
- Score < 0.05: Original camera image
- Score 0.05-0.15: Some recompression (normal sharing)
- Score > 0.20: Likely manipulated

#### B. EXIF Metadata Analysis
```python
def analyze_exif(image_path):
    exif = get_exif_data(image_path)
    suspicious = False
    
    if exif is None:
        suspicious = True  # Screenshots have no EXIF
    
    software = exif.get('Software', '')
    editors = ['Photoshop', 'GIMP', 'Paint', 'Snapseed']
    if any(ed in software for ed in editors):
        suspicious = True
    
    if not exif.get('Make') and not exif.get('Model'):
        suspicious = True  # No camera info
    
    return suspicious
```

#### C. Screenshot Detection
Three conditions must ALL be true:

1. **Aspect Ratio Match:** Common phone screen ratios
   - 2.16, 2.17, 1.78, 2.0, 2.165

2. **Uniform Bars:** Low variance in top/bottom 5%
   ```python
   top_bar_std < 5 and bottom_bar_std < 5
   ```

3. **High Edge Density:** > 15% of pixels are edges
   ```python
   edges = cv2.Canny(gray, 50, 150)
   edge_ratio = edges.sum() / (255 * total_pixels)
   ```

#### D. Copy-Move Forgery Detection
```python
def detect_copy_move_forgery(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Divide into 16x16 blocks with 50% overlap
    blocks = []
    for y in range(0, h-16, 8):
        for x in range(0, w-16, 8):
            block = gray[y:y+16, x:x+16]
            # Compute DCT features (top-left 4x4 = 16D)
            dct = cv2.dct(block.astype(float))
            features = dct[:4, :4].flatten()
            blocks.append((features, x, y))
    
    # Sort by features (lexicographic)
    blocks.sort(key=lambda b: tuple(b[0]))
    
    # Find similar adjacent blocks
    duplicates = 0
    for i in range(len(blocks)-1):
        feat_diff = np.abs(blocks[i][0] - blocks[i+1][0]).sum()
        if feat_diff < 10:  # Very similar
            spatial_dist = distance(blocks[i][1:], blocks[i+1][1:])
            if spatial_dist > 32:  # Not adjacent
                duplicates += 1
    
    return min(duplicates / len(blocks) * 10, 1.0)
```

#### E. Noise Consistency Analysis
```python
def analyze_noise_consistency(image):
    # Extract noise using Laplacian
    noise = cv2.Laplacian(gray, cv2.CV_64F)
    
    # Divide into 4x4 grid
    noise_levels = []
    for region in divide_into_grid(noise, 4, 4):
        noise_levels.append(region.std())
    
    # Coefficient of variation
    cv = np.std(noise_levels) / np.mean(noise_levels)
    return min(cv * 2, 1.0)
```

**Interpretation:**
- Real photos: uniform noise (low CV)
- Manipulated: different noise in different regions (high CV)

---

## 3. Model Specifications

### InsightFace buffalo_l

| Property | Value |
|----------|-------|
| Detection Model | SCRFD-10G |
| Recognition Model | ArcFace (w600k_r50) |
| Embedding Dimension | 512 |
| Detection Input | 640x640 |
| Recognition Input | 112x112 |
| Framework | ONNX Runtime |
| Memory | ~300MB |
| CPU Inference | 300-700ms total |
| GPU Inference | 70-150ms total |

### EasyOCR

| Property | Value |
|----------|-------|
| Languages | English only |
| Framework | PyTorch + ONNX |
| Detection Model | CRAFT |
| Recognition Model | ResNet + LSTM |
| Memory | ~200MB |
| CPU Inference | 2-5 seconds |

---

## 4. Threshold Reference

### Face Matching (0-1 scale internally, 0-100 for API)

| Threshold | Value | Effect |
|-----------|-------|--------|
| FACE_MATCH_APPROVE | 0.55 | >= 55% = auto-approve (same person) |
| FACE_MATCH_REVIEW | 0.40 | 40-54% = manual review |
| FACE_MATCH_REJECT | 0.30 | < 30% = auto-reject (different person) |
| THRESHOLD_PASS (API) | 90 | >= 90/100 = "passed" status |
| THRESHOLD_WARNING (API) | 70 | >= 70/100 = "warning" status |

### Liveness Detection

| Threshold | Value | Effect |
|-----------|-------|--------|
| LIVENESS_THRESHOLD | 0.5 | >= 0.5 = live person |

### Image Quality

| Threshold | Value | Effect |
|-----------|-------|--------|
| MIN_DETECTION_CONFIDENCE | 0.80 | Face detection confidence |
| MIN_FACE_SIZE | 40 | Minimum face dimension (px) |
| BLUR_THRESHOLD | 50.0 | Laplacian variance for blur |
| DARK_THRESHOLD | 40.0 | Too dark if brightness < 40 |
| BRIGHT_THRESHOLD | 240.0 | Overexposed if brightness > 240 |

### Risk Scoring Weights

| Component | Weight | Notes |
|-----------|--------|-------|
| Face Match | 0.35 | Highest weight (identity) |
| Liveness | 0.25 | Anti-spoofing importance |
| OCR Confidence | 0.20 | Document quality |
| Fraud Score | 0.20 | Document authenticity |

---

## 5. Mathematical Formulas

### Cosine Similarity (Face Matching)
```
similarity(e₁, e₂) = (e₁ · e₂) / (||e₁|| × ||e₂||)
```

For L2-normalized embeddings (||e|| = 1):
```
similarity(e₁, e₂) = e₁ · e₂
```

Range: [0, 1] where 1 = identical faces

### Risk Score Computation
```
risk_score = 0.35 × (1 - face_match_score)
           + 0.25 × (1 - liveness_score)
           + 0.20 × (1 - ocr_confidence)
           + 0.20 × fraud_score

risk_score = clamp(risk_score, 0, 1)
```

### OCR Confidence Blending
```
final_confidence = max(0, 0.4 × field_confidence + 0.6 × ocr_engine_confidence - penalties)
```

Where penalties (capped at 0.30):
- No name: -0.08
- No document number: -0.10
- No DOB: -0.05
- Invalid number format: -0.10

### Status Determination

**Auto-Reject if ANY:**
- face_match_score < 0.30
- fraud_score > 0.70
- liveness_score < 0.30
- risk_score > 0.60

**Auto-Approve if ALL:**
- face_match_score >= 0.55
- liveness_score >= 0.50
- ocr_confidence >= 0.50
- fraud_score < 0.35
- risk_score < 0.25

**Otherwise:** manual_review

---

## 6. Data Flow Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT                                     │
│   Document Image + Selfie Image (file upload or S3 URLs)        │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    IMAGE PREPROCESSING                           │
│   • Load RGB images                                              │
│   • Resize to max 1024px                                         │
│   • Quality checks (blur, brightness)                            │
└────────────────────────────┬────────────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│ FACE PIPELINE │  │  OCR PIPELINE │  │FRAUD PIPELINE │
│               │  │               │  │               │
│ 1. SCRFD      │  │ 1. Deskew     │  │ 1. ELA        │
│    detection  │  │ 2. Threshold  │  │ 2. EXIF       │
│ 2. Quality    │  │ 3. Upscale 2x │  │ 3. Screenshot │
│    validation │  │ 4. EasyOCR    │  │ 4. Copy-move  │
│ 3. ArcFace    │  │ 5. Extract    │  │ 5. Noise      │
│    embedding  │  │    fields     │  │    analysis   │
│ 4. Cosine     │  │ 6. Compute    │  │ 6. Aggregate  │
│    similarity │  │    confidence │  │    score      │
└───────┬───────┘  └───────┬───────┘  └───────┬───────┘
        │                  │                  │
        │   ┌──────────────┘                  │
        │   │    ┌────────────────────────────┘
        ▼   ▼    ▼
┌───────────────────┐
│ LIVENESS PIPELINE │
│                   │
│ Heuristic:        │
│ • Sharpness       │
│ • Saturation      │
│ • High-freq       │
│ • Color variance  │
└─────────┬─────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    RISK SCORING                                  │
│   Weighted combination of all scores → risk_score (0-1)         │
│   Status determination: approved / manual_review / rejected      │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    MONGODB STORAGE                               │
│   Store complete record (optional, graceful fail)               │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                       RESPONSE                                   │
│   JSON with all scores, status, explanation, OCR data           │
└─────────────────────────────────────────────────────────────────┘
```

---

## 7. Current Limitations

### Face Detection
| Limitation | Impact | Workaround |
|------------|--------|------------|
| Rotated/tilted faces | May fail detection | User guidance to face camera |
| Sunglasses/masks | Low quality warning | Request removal |
| Very small faces | Rejected (< 40px) | User should move closer |
| Multiple faces | Warning only | Manual review |

### OCR
| Limitation | Impact | Workaround |
|------------|--------|------------|
| Hindi text | Not supported | English documents only |
| Handwritten text | Not recognized | Printed documents only |
| Severe blur | Very low confidence | Quality rejection |
| Complex layouts | Field misassignment | Manual review |

### Liveness
| Limitation | Impact | Workaround |
|------------|--------|------------|
| High-quality prints | May pass | Consider video liveness |
| Digital screens | May not detect | Heuristic limitations |
| Model weights missing | Fallback to heuristic | Less accurate |

### Fraud Detection
| Limitation | Impact | Workaround |
|------------|--------|------------|
| Sophisticated edits | May not detect | Professional forensics |
| EXIF stripping | Not detected | Combined with other checks |
| Similar texture copy-move | May miss | DCT feature limitations |

---

## 8. Configuration Reference

### Environment Variables (.env)
```bash
# Application
APP_NAME=Aarna KYC
DEBUG=True

# Database
MONGODB_URL=mongodb://localhost:27017
MONGODB_DB_NAME=aarna_kyc

# Paths
UPLOAD_DIR=./uploads
MODELS_DIR=./models

# Face Matching (0.0-1.0)
FACE_MATCH_APPROVE=0.55
FACE_MATCH_REVIEW=0.40
FACE_MATCH_REJECT=0.30

# Liveness
LIVENESS_THRESHOLD=0.5

# Risk Weights (sum to 1.0)
WEIGHT_FACE_MATCH=0.35
WEIGHT_LIVENESS=0.25
WEIGHT_OCR_CONFIDENCE=0.20
WEIGHT_FRAUD=0.20
```

### API Configuration
```python
# Rate Limiting
rate_limit = "10/minute"  # Per IP address

# File Size
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

# Download Timeout
DOWNLOAD_TIMEOUT = 30.0  # seconds
```

---

## 9. Performance Characteristics

### Inference Time (CPU)
| Component | Time |
|-----------|------|
| Face Detection (SCRFD) | 200-500ms |
| Face Embedding (ArcFace) | 100-200ms |
| OCR (EasyOCR) | 2000-5000ms |
| Liveness (Heuristic) | 5-20ms |
| Fraud Detection | 300-800ms |
| **Total KYC** | **2.6-6.5s** |

### Inference Time (GPU)
| Component | Time |
|-----------|------|
| Face Detection | 50-100ms |
| Face Embedding | 20-50ms |
| OCR | 1000-2000ms |
| **Total KYC** | **1.1-2.2s** |

### Memory Usage
| Component | Memory |
|-----------|--------|
| InsightFace | ~300MB |
| EasyOCR | ~200MB |
| Image buffers | ~30MB |
| **Total** | **~530MB** |

---

## 10. API Reference

### POST /api/v1/kyc/verify
Full KYC verification with file upload.

**Request:** multipart/form-data
- document: File (image/jpeg, image/png)
- selfie: File (image/jpeg, image/png)
- document_type: "aadhaar" | "pan"

**Response:** KYCResponse
```json
{
  "id": "string",
  "status": "approved|manual_review|rejected",
  "face_match_score": 0.82,
  "liveness_score": 0.91,
  "ocr_confidence": 0.85,
  "fraud_score": 0.15,
  "risk_score": 0.23,
  "explanation": ["string"],
  "ocr_data": {
    "name": "string",
    "dob": "string",
    "document_number": "string",
    "address": "string",
    "pincode": "string",
    "confidence": 0.85
  },
  "created_at": "datetime"
}
```

### POST /api/v1/face-match/verify
Face matching with pre-signed S3 URLs.

**Request:** application/json
```json
{
  "documentImageUrl": "string",
  "selfieImageUrl": "string"
}
```

**Response:** FaceMatchResult
```json
{
  "faceMatchScore": 91.83,
  "matchStatus": "passed|warning|failed",
  "detectedFaceCount": {
    "document": 1,
    "selfie": 1
  },
  "imageQualityWarnings": ["BLURRY_DOCUMENT"],
  "flaggedAnomalies": ["MULTIPLE_FACES_SELFIE"],
  "meta": {
    "thresholds": {"passed": 90, "warning": 70},
    "processingTimeMs": 1840
  }
}
```

---

## 11. Open Source Licenses

All dependencies are permissively licensed for commercial use:

| Package | License | Commercial OK |
|---------|---------|---------------|
| FastAPI | MIT | Yes |
| InsightFace | Apache 2.0 | Yes |
| EasyOCR | Apache 2.0 | Yes |
| PyTorch | BSD-3 | Yes |
| ONNX Runtime | MIT | Yes |
| OpenCV | Apache 2.0 | Yes |
| NumPy | BSD | Yes |
| Pillow | HPND | Yes |
| Motor/PyMongo | Apache 2.0 | Yes |
| httpx | BSD-3 | Yes |
| SlowAPI | MIT | Yes |
| python-dotenv | BSD | Yes |

**No GPL or restrictive licenses.** Safe for proprietary/commercial deployment.

---

*Last updated: May 21, 2026*
