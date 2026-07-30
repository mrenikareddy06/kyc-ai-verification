import cv2
import numpy as np
from pathlib import Path


def load_image_cv2(image_path: str) -> np.ndarray:
    """Load image using OpenCV (BGR format)."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot load image: {image_path}")
    return img


def load_image_rgb(image_path: str) -> np.ndarray:
    """Load image and convert to RGB."""
    img = load_image_cv2(image_path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_image(image: np.ndarray, max_size: int = 1024) -> np.ndarray:
    """Resize image maintaining aspect ratio."""
    h, w = image.shape[:2]
    if max(h, w) <= max_size:
        return image
    scale = max_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def save_upload(file_bytes: bytes, filename: str, upload_dir: Path) -> str:
    """Save uploaded file and return path."""
    file_path = upload_dir / filename
    with open(file_path, "wb") as f:
        f.write(file_bytes)
    return str(file_path)
