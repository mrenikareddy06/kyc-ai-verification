import os
import sys
import urllib.request
import hashlib

# Model URLs from Silent-FaceAntiSpoofing releases
MODELS = {
    "2.7_80x80_MiniFASNetV2.pth": {
        "url": "https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/raw/master/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth",
        "size_mb": 1.1,
    },
    "4_0_0_80x80_MiniFASNetV1SE.pth": {
        "url": "https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/raw/master/resources/anti_spoof_models/4_0_0_80x80_MiniFASNetV1SE.pth",
        "size_mb": 2.4,
    },
}

def get_models_dir():
    """Get the models/anti_spoof directory path."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    models_dir = os.path.join(project_root, "models", "anti_spoof")
    os.makedirs(models_dir, exist_ok=True)
    return models_dir


def download_file(url: str, dest_path: str, desc: str = ""):
    """Download a file with progress indicator."""
    print(f"Downloading {desc}...")
    print(f"  URL: {url}")
    print(f"  Destination: {dest_path}")
    
    try:
        urllib.request.urlretrieve(url, dest_path)
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"  Downloaded: {size_mb:.2f} MB")
        return True
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def main():
    print("=" * 60)
    print("Silent-FaceAntiSpoofing Model Downloader")
    print("=" * 60)
    print()
    
    models_dir = get_models_dir()
    print(f"Models directory: {models_dir}")
    print()
    
    # Download each model
    success_count = 0
    for model_name, info in MODELS.items():
        dest_path = os.path.join(models_dir, model_name)
        
        if os.path.exists(dest_path):
            print(f"[SKIP] {model_name} already exists")
            success_count += 1
            continue
        
        if download_file(info["url"], dest_path, model_name):
            success_count += 1
            print(f"[OK] {model_name}")
        else:
            print(f"[FAIL] {model_name}")
        print()
    
    print("=" * 60)
    print(f"Downloaded {success_count}/{len(MODELS)} models")
    
    if success_count == len(MODELS):
        print()
        print("To use these models, copy the recommended one:")
        print(f"  copy models\\anti_spoof\\2.7_80x80_MiniFASNetV2.pth models\\anti_spoof\\MiniFASNetV2.pth")
        print()
        print("Note: The current liveness_pipeline.py expects MiniFASNetV2.pth")
        print("You may need to update the model loading code to use the new weights.")
    
    return 0 if success_count == len(MODELS) else 1


if __name__ == "__main__":
    sys.exit(main())
