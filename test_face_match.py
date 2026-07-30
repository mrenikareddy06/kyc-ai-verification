"""
Face Matching Test Script
=========================
Tests that the face recognition correctly:
1. MATCHES same person (document face vs their selfie) → HIGH score (>0.55)
2. REJECTS different person (document face vs stranger selfie) → LOW score (<0.40)

Usage:
    python test_face_match.py --selfie path/to/your_selfie.jpg --stranger path/to/different_person.jpg

If you don't provide --stranger, it will only test the match with your selfie.
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.pipelines.face_pipeline import (
    detect_faces,
    cosine_similarity,
    check_image_quality,
    validate_face_detection,
)
from app.utils.image_processing import load_image_rgb, resize_image


def analyze_face(image_path: str, label: str):
    """Detect and analyze face in an image."""
    print(f"\n{'='*50}")
    print(f"  {label}: {os.path.basename(image_path)}")
    print(f"{'='*50}")

    # Quality check
    quality = check_image_quality(image_path)
    print(f"  Quality: {'PASS' if quality['passed'] else 'FAIL'}")
    print(f"  Sharpness: {quality['sharpness']} (need >50)")
    print(f"  Brightness: {quality['brightness']} (need 40-240)")
    if quality['issues']:
        for issue in quality['issues']:
            print(f"  WARNING: {issue}")

    # Face detection
    img = load_image_rgb(image_path)
    img = resize_image(img, max_size=1024)
    faces = detect_faces(img)

    validation = validate_face_detection(faces, img.shape, label)
    print(f"  Faces found: {validation['face_count']}")
    print(f"  Valid: {'YES' if validation['valid'] else 'NO'}")
    if 'det_score' in validation:
        print(f"  Detection confidence: {validation['det_score']*100:.1f}%")
    if validation['issues']:
        for issue in validation['issues']:
            print(f"  WARNING: {issue}")

    if validation['valid']:
        face = validation['face']
        bbox = face.bbox
        print(f"  Face position: [{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]")
        print(f"  Face size: {bbox[2]-bbox[0]:.0f}x{bbox[3]-bbox[1]:.0f} px")
        return face.normed_embedding
    return None


def compare(emb1, emb2, label1, label2):
    """Compare two embeddings and show result."""
    score = cosine_similarity(emb1, emb2)
    print(f"\n{'='*50}")
    print(f"  COMPARISON: {label1} vs {label2}")
    print(f"{'='*50}")
    print(f"  Cosine Similarity: {score:.4f} ({score*100:.1f}%)")

    if score >= 0.55:
        print(f"  Result: [PASS] SAME PERSON (score >= 0.55 threshold)")
    elif score >= 0.40:
        print(f"  Result: [REVIEW] UNCERTAIN - needs manual review (0.40-0.55)")
    else:
        print(f"  Result: [FAIL] DIFFERENT PERSON (score < 0.40)")

    return score


def main():
    parser = argparse.ArgumentParser(description="Test face matching accuracy")
    parser.add_argument("--doc", default="uploads/f5c60162_doc.png",
                        help="Path to document image (Aadhaar/PAN)")
    parser.add_argument("--selfie", default="uploads/f5c60162_selfie.jpg",
                        help="Path to matching selfie (same person as document)")
    parser.add_argument("--stranger", default=None,
                        help="Path to different person's photo (should be REJECTED)")
    args = parser.parse_args()

    print("\n" + "="*50)
    print("  AARNA KYC - FACE MATCHING TEST")
    print("="*50)

    # Analyze document
    doc_emb = analyze_face(args.doc, "DOCUMENT")
    if doc_emb is None:
        print("\nERROR: Cannot extract face from document. Test aborted.")
        return

    # Analyze selfie (same person)
    selfie_emb = analyze_face(args.selfie, "SELFIE (same person)")
    if selfie_emb is None:
        print("\nERROR: Cannot extract face from selfie. Test aborted.")
        return

    # Compare same person
    same_score = compare(doc_emb, selfie_emb, "Document", "Selfie (same person)")

    # If stranger provided, test rejection
    if args.stranger:
        stranger_emb = analyze_face(args.stranger, "STRANGER (different person)")
        if stranger_emb is not None:
            diff_score = compare(doc_emb, stranger_emb, "Document", "Stranger (different person)")

            # Summary
            print(f"\n{'='*50}")
            print(f"  SUMMARY")
            print(f"{'='*50}")
            print(f"  Same person score:      {same_score:.4f} {'[PASS]' if same_score >= 0.55 else '[FAIL]'}")
            print(f"  Different person score: {diff_score:.4f} {'[PASS]' if diff_score < 0.40 else '[FAIL]'}")
            gap = same_score - diff_score
            print(f"  Discrimination gap:     {gap:.4f} (higher = better, need >0.15)")
            if same_score >= 0.55 and diff_score < 0.40:
                print(f"\n  [PASS] FACE RECOGNITION IS WORKING CORRECTLY")
            else:
                print(f"\n  [WARN] FACE RECOGNITION NEEDS ATTENTION")
        else:
            print("\nWARNING: Cannot extract face from stranger image.")
    else:
        print(f"\n{'='*50}")
        print(f"  TIP: To test rejection, run with --stranger flag:")
        print(f"  python test_face_match.py --stranger path/to/different_person.jpg")
        print(f"{'='*50}")


if __name__ == "__main__":
    main()
