# Aarna KYC

Aarna KYC is an AI-powered identity verification project that helps check whether a person’s document and selfie belong to the same person. It combines face recognition, OCR, liveness detection, and fraud analysis into one simple workflow.

## What this project does

The system can:
- verify a document image and a selfie together
- extract key information from identity documents
- compare the face on the document with the selfie
- detect possible spoofing or fake-image attempts
- assign a risk-based decision such as approved, manual review, or rejected

## Why this project matters

This project is useful for building secure and smart KYC systems. It can support real-world applications such as:
- customer onboarding
- identity verification
- fraud detection
- digital document checks

## Main features

- Upload a document and selfie
- Use AI to compare faces
- Extract text from documents
- Detect suspicious or low-quality images
- Return a clear verification result

## How it works

1. A user uploads an identity document and a selfie.
2. The system reads the document and extracts useful information.
3. It detects and compares faces between the two images.
4. It checks whether the selfie looks live and not fake.
5. It analyzes the image for fraud or tampering signs.
6. It produces a final decision with a risk score.

## Quick start

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate it

On Windows:
```bash
.venv\Scripts\activate
```

On Mac/Linux:
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Then open:
- http://localhost:8000/ for the web interface
- http://localhost:8000/docs for the API documentation

## Project structure

- app/ - backend logic and AI processing
- frontend/ - simple demo UI
- scripts/ - helper scripts
- uploads/ - temporary uploaded files

## Tech stack

- FastAPI for the backend
- Python for the AI workflow
- InsightFace for face detection and matching
- EasyOCR for document text extraction
- OpenCV for image processing
- MongoDB for storing verification results

## Notes

Some advanced features such as liveness detection can be improved further with better model weights. The system also includes a fallback heuristic mode when full model files are not available.

## License

This project is for educational and demonstration purposes.
