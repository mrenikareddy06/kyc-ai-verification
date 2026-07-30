# Future Enhancements

Potential improvements for the Face Match Agent (out of scope for ANRAA-1386).

---

## High Priority

### 1. Silent-FaceAntiSpoofing Model Weights
- Current: Heuristic-based liveness detection (blur, saturation, texture analysis)
- Improvement: Download pre-trained MiniFASNetV2 weights from Silent-Face-Anti-Spoofing repo
- Benefit: More accurate spoof detection (photos of photos, screens)
- Effort: Low (model architecture exists, just need compatible weights)

### 2. Video-Based Liveness Detection
- Current: Single image analysis
- Improvement: Request 3-5 second video, analyze:
  - Blink detection
  - Head movement
  - Lip sync with random phrase
- Benefit: Much harder to spoof than single photo
- Effort: Medium-High

### 3. PAN Card Template Validation
- Current: Basic OCR extraction
- Improvement: Validate against official PAN card template:
  - Logo position and size
  - Font consistency
  - Hologram region detection
  - QR code validation (if present)
- Benefit: Detect forged/tampered PAN cards
- Effort: Medium

### 4. Hindi + Regional Language OCR
- Current: English only (removed Hindi due to accuracy issues)
- Improvement: Re-add Hindi with better preprocessing:
  - Devanagari-specific binarization
  - Language-aware confidence scoring
  - Transliteration fallback
- Benefit: Better extraction from bilingual Aadhaar cards
- Effort: Medium

---

## Medium Priority

### 5. Auto-Rotate and Deskew Documents
- Current: Expects properly oriented images
- Improvement: 
  - Detect document orientation using edge detection
  - Auto-rotate 90/180/270 degrees
  - Deskew using Hough transform
- Benefit: Handle mobile uploads (often rotated)
- Effort: Low-Medium

### 6. Document Auto-Crop
- Current: Expects cropped document
- Improvement:
  - Detect document edges in photo
  - Perspective correction (bird's eye view)
  - Remove background
- Benefit: Users can photograph document on table
- Effort: Medium

### 7. Face Quality Scoring
- Current: Basic blur/brightness checks
- Improvement: Comprehensive face quality metrics:
  - Pose angle (yaw, pitch, roll)
  - Occlusion detection (glasses, mask, hair)
  - Expression neutrality
  - Eye openness
- Benefit: Better match accuracy, reject poor quality early
- Effort: Medium

### 8. Aadhaar XML/QR Verification
- Current: OCR-based extraction only
- Improvement: 
  - Parse Aadhaar QR code (contains signed XML)
  - Verify digital signature with UIDAI public key
  - Cross-check OCR data with QR data
- Benefit: Cryptographic proof of authenticity
- Effort: Medium

---

## Lower Priority

### 9. Webhook Notifications
- Current: Synchronous API response only
- Improvement: 
  - Accept webhook URL in request
  - POST result to webhook when processing completes
  - Support async/background processing for large batches
- Benefit: Better integration with external systems
- Effort: Low

### 10. Batch Processing API
- Current: Single document per request
- Improvement:
  - Accept multiple document/selfie pairs
  - Process in parallel
  - Return aggregated results
- Benefit: Bulk onboarding scenarios
- Effort: Medium

### 11. Result Caching
- Current: No caching
- Improvement:
  - Hash document image
  - Cache results for identical re-submissions
  - TTL-based expiration
- Benefit: Faster repeated verifications, reduce compute
- Effort: Low

### 12. GPU Acceleration
- Current: CPU-only (CPUExecutionProvider)
- Improvement:
  - Add CUDAExecutionProvider for NVIDIA GPUs
  - TensorRT optimization for production
- Benefit: 5-10x faster inference
- Effort: Low (code change) / Medium (infrastructure)

### 13. Model Quantization
- Current: Full precision models
- Improvement:
  - INT8 quantization for InsightFace models
  - ONNX optimization
- Benefit: 2-3x faster on CPU, smaller memory footprint
- Effort: Medium

### 14. Audit Logging
- Current: Basic logging
- Improvement:
  - Structured audit logs for compliance
  - Log all verification attempts with timestamps
  - PII masking in logs
  - Integration with SIEM systems
- Benefit: Regulatory compliance, forensics
- Effort: Medium

### 15. A/B Testing Framework
- Current: Fixed thresholds
- Improvement:
  - Configurable threshold profiles
  - Traffic splitting for testing new models
  - Metrics collection for comparison
- Benefit: Data-driven threshold tuning
- Effort: High

---

## Infrastructure Improvements

### 16. S3 Direct Streaming
- Current: Download full image to memory
- Improvement: Stream directly from S3 to processing pipeline
- Benefit: Lower memory usage, faster for large images

### 17. Kubernetes Deployment
- Current: Single instance
- Improvement: 
  - Horizontal pod autoscaling
  - Model serving with Triton/TorchServe
  - Separate pods for CPU-heavy vs IO-heavy tasks

### 18. Prometheus Metrics
- Current: None
- Improvement:
  - Request latency histograms
  - Model inference times
  - Error rates by type
  - Queue depths

### 19. Circuit Breaker
- Current: None
- Improvement:
  - Fail fast when downstream services are down
  - Graceful degradation (skip optional checks)

---

## Security Enhancements

### 20. Input Sanitization
- Validate image dimensions and file size limits
- Scan for malicious payloads in image metadata
- Rate limiting per user ID (not just IP)

### 21. Encryption at Rest
- Encrypt uploaded images before storing
- Key rotation support

### 22. mTLS for Internal Services
- Mutual TLS between microservices
- Certificate-based authentication

---

## Open Source Dependencies

All current dependencies are permissively licensed:

| Package | License | Commercial Use |
|---------|---------|----------------|
| FastAPI | MIT | Yes |
| InsightFace | Apache 2.0 | Yes |
| EasyOCR | Apache 2.0 | Yes |
| PyTorch | BSD-3 | Yes |
| OpenCV | Apache 2.0 | Yes |
| ONNX Runtime | MIT | Yes |

No licensing concerns for production deployment.

---

## Notes

- Priority order is subjective and depends on business needs
- Some improvements require additional infrastructure (GPU, Redis, etc.)
- Video liveness would require frontend changes (WebRTC)
- Aadhaar QR verification requires UIDAI public key access
