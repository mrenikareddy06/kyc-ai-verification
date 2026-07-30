import os
import cv2
import logging
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional

from app.core.config import settings
from app.utils.image_processing import load_image_cv2

logger = logging.getLogger(__name__)

# Singleton model holder
_liveness_model: Optional[nn.Module] = None
_model_weights_loaded: bool = False


class MiniFASNetV2(nn.Module):
    """Simplified MiniFASNet V2 for liveness detection.
    Uses a lightweight CNN to classify real vs spoof from cropped face images.
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 2),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# Possible model weight paths (in order of preference)
MODEL_PATHS = [
    "MiniFASNetV2.pth",
    "2.7_80x80_MiniFASNetV2.pth",
    "4_0_0_80x80_MiniFASNetV1SE.pth",
]


def get_liveness_model() -> Optional[nn.Module]:
    """Load liveness model. Tries multiple model paths in MODEL_PATHS."""
    global _liveness_model, _model_weights_loaded
    if _liveness_model is not None:
        return _liveness_model

    model = MiniFASNetV2()
    _model_weights_loaded = False
    
    for model_filename in MODEL_PATHS:
        model_path = settings.ANTI_SPOOF_MODEL_DIR / model_filename
        
        if model_path.exists():
            try:
                state_dict = torch.load(str(model_path), map_location="cpu", weights_only=True)
                model.load_state_dict(state_dict, strict=False)
                logger.info(f"Liveness model loaded from {model_filename}")
                _model_weights_loaded = True
                break
            except Exception as e:
                logger.warning(f"Could not load {model_filename}: {e}")
                continue
    
    if not _model_weights_loaded:
        logger.warning(
            f"No liveness model weights found in {settings.ANTI_SPOOF_MODEL_DIR}. "
            "Using heuristic-based liveness detection. "
            "Run: python scripts/download_liveness_model.py to download weights."
        )

    model.eval()
    _liveness_model = model
    return _liveness_model


def preprocess_face_for_liveness(face_image: np.ndarray, target_size: int = 80) -> torch.Tensor:
    """Preprocess cropped face for liveness model."""
    face = cv2.resize(face_image, (target_size, target_size))
    face = face.astype(np.float32) / 255.0
    face = (face - 0.5) / 0.5  # Normalize to [-1, 1]
    face = np.transpose(face, (2, 0, 1))  # HWC -> CHW
    tensor = torch.from_numpy(face).unsqueeze(0)
    return tensor


def detect_liveness_heuristic(image: np.ndarray) -> Dict:
    """
    Heuristic-based liveness detection when model weights aren't available.
    Analyzes:
    - Laplacian variance (blur/sharpness)
    - Color distribution (skin-like saturation)
    - Frequency analysis (texture richness)
    - Color channel variance (real faces have natural color variation)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Color saturation analysis
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation_mean = hsv[:, :, 1].mean()

    # Frequency analysis
    f_transform = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.abs(f_shift)
    high_freq_ratio = np.sum(magnitude > np.mean(magnitude)) / magnitude.size

    # Color channel variance (real skin has natural variation)
    b, g, r = cv2.split(image)
    color_std = np.mean([b.std(), g.std(), r.std()])

    # Score computation
    score = 0.0

    # Sharp images are more likely real (webcams typically > 30)
    if laplacian_var > 50:
        score += 0.3
    elif laplacian_var > 20:
        score += 0.2
    elif laplacian_var > 5:
        score += 0.1

    # Good saturation suggests real skin
    if 20 < saturation_mean < 160:
        score += 0.25
    elif saturation_mean > 5:
        score += 0.1

    # High frequency content suggests real texture
    if high_freq_ratio > 0.2:
        score += 0.25
    elif high_freq_ratio > 0.1:
        score += 0.15

    # Natural color variation in real faces
    if color_std > 30:
        score += 0.2
    elif color_std > 15:
        score += 0.1

    return {
        "score": round(min(score, 1.0), 4),
        "is_live": score >= settings.LIVENESS_THRESHOLD,
    }


def detect_liveness(image_path: str, face_bbox: Optional[list] = None) -> Dict:
    """
    Run liveness detection on selfie image.
    If model weights are available, uses MiniFASNet.
    Otherwise falls back to heuristic analysis.

    Returns: {"score": float, "is_live": bool}
    """
    image = load_image_cv2(image_path)
    if image is None:
        return {"score": 0.0, "is_live": False}

    # Crop face region if bbox provided
    if face_bbox:
        x1, y1, x2, y2 = [int(b) for b in face_bbox[:4]]
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        face_crop = image[y1:y2, x1:x2]
    else:
        face_crop = image

    if face_crop.size == 0:
        return {"score": 0.0, "is_live": False}

    # Try model-based detection if weights were loaded
    model = get_liveness_model()

    if model is not None and _model_weights_loaded:
        try:
            input_tensor = preprocess_face_for_liveness(face_crop)
            with torch.no_grad():
                output = model(input_tensor)
                probabilities = torch.softmax(output, dim=1)
                live_prob = probabilities[0][1].item()

            return {
                "score": round(live_prob, 4),
                "is_live": live_prob >= settings.LIVENESS_THRESHOLD,
            }
        except Exception as e:
            logger.error(f"Model liveness detection failed: {e}")

    # Fallback to heuristic
    return detect_liveness_heuristic(face_crop)
