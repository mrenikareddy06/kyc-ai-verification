# Aarna KYC - AI KYC + Face Recognition System

## Architecture

```
app/
├── main.py                  # FastAPI entry point
├── api/
│   ├── kyc_routes.py        # KYC verification endpoints
│   └── face_match_routes.py # Face match API (pre-signed URLs)
├── core/
│   └── config.py            # Settings & configuration
├── database/
│   └── mongodb.py           # MongoDB connection
├── models/
│   └── kyc_record.py        # Document schema for MongoDB
├── pipelines/
│   ├── ocr_pipeline.py      # EasyOCR extraction (English + Hindi)
│   ├── face_pipeline.py     # SCRFD + ArcFace (InsightFace)
│   └── liveness_pipeline.py # MiniFASNet liveness detection
├── schemas/
│   ├── kyc.py               # KYC response schemas
│   └── face_match.py        # Face match response schemas
├── services/
│   ├── kyc_service.py       # KYC orchestrator
│   ├── face_match_service.py# Face match service
│   └── risk_scoring.py      # Risk engine
└── utils/
    ├── image_processing.py  # Image helpers
    └── fraud_detection.py   # ELA, EXIF, screenshot checks
```

## Prerequisites

- Python 3.10+
- MongoDB running locally (port 27017) - optional, app works without it
- CPU or CUDA-capable GPU (optional, for faster inference)

## Local Setup

### 1. Create virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

**Note:** For GPU support, install `onnxruntime-gpu` instead of `onnxruntime`:
```bash
pip install onnxruntime-gpu==1.17.0
```

### 3. Start MongoDB (optional)

```bash
# Using Docker
docker run -d -p 27017:27017 --name mongo mongo:7

# Or install MongoDB locally
# https://www.mongodb.com/docs/manual/installation/
```

### 4. Run the server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Open API docs

Navigate to: http://localhost:8000/docs

## API Endpoints

### 1. KYC Verify (file upload)

```bash
curl -X POST http://localhost:8000/api/v1/kyc/verify \
  -F "document=@/path/to/aadhaar.jpg" \
  -F "selfie=@/path/to/selfie.jpg" \
  -F "document_type=aadhaar"
```

### 2. Face Match (pre-signed URLs)

```bash
curl -X POST http://localhost:8000/api/v1/face-match/verify \
  -H "Content-Type: application/json" \
  -d '{
    "documentImageUrl": "https://s3.../document.jpg",
    "selfieImageUrl": "https://s3.../selfie.jpg"
  }'
```

Response:
```json
{
  "faceMatchScore": 87.5,
  "matchStatus": "passed",
  "detectedFaceCount": {"document": 1, "selfie": 1},
  "imageQualityWarnings": [],
  "flaggedAnomalies": [],
  "meta": {"thresholds": {"passed": 90, "warning": 70}, "processingTimeMs": 2340}
}
```

### KYC Response format

```json
{
  "id": "6789abcdef012345",
  "status": "approved",
  "face_match_score": 0.81,
  "liveness_score": 0.92,
  "ocr_confidence": 0.95,
  "fraud_score": 0.07,
  "risk_score": 0.11,
  "explanation": [
    "High face similarity",
    "Liveness passed",
    "OCR confidence high",
    "No fraud indicators detected"
  ],
  "ocr_data": {
    "name": "John Doe",
    "dob": "15/08/1990",
    "document_number": "123412341234",
    "address": "123 Main St, City",
    "pincode": "560001",
    "confidence": 0.95
  },
  "created_at": "2024-01-15T10:30:00"
}
```

## Face Models

InsightFace `buffalo_l` models download automatically on first run.
They include:
- **SCRFD** - Face detection
- **ArcFace** - 512D face embeddings

Models are cached at `~/.insightface/models/buffalo_l/`

## Liveness Model (Optional)

For production liveness detection, download weights:
```bash
python scripts/download_liveness_model.py
```

Or place trained MiniFASNet weights at:
```
models/anti_spoof/MiniFASNetV2.pth
```

Without weights, the system uses heuristic-based liveness detection (blur analysis, color distribution, frequency analysis).

## Decision Thresholds

| Metric | Approve | Review | Reject |
|--------|---------|--------|--------|
| Face Match | >= 0.55 | 0.40 - 0.55 | < 0.40 |
| Liveness | >= 0.50 | - | < 0.30 |
| Fraud Score | < 0.30 | 0.30 - 0.70 | > 0.70 |

## Docker Compose (Optional)

```bash
docker-compose up --build
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | FastAPI |
| Database | MongoDB (Motor async driver) |
| Face Detection | SCRFD (InsightFace) |
| Face Recognition | ArcFace buffalo_l |
| OCR | PaddleOCR |
| Liveness | MiniFASNet / Heuristic |
| Fraud | ELA + EXIF + Screenshot detection |
