import argparse
import os
import shutil
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(root: Path) -> List[Path]:
    files: List[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            files.append(p)
    return files


def load_image(path: Path) -> np.ndarray:
    # cv2 handles unicode paths reliably via imdecode
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def unique_dest(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    parent = dest.parent
    i = 1
    while True:
        candidate = parent / f"{stem}__{i}{suffix}"
        if not candidate.exists():
            return candidate
        i += 1


def _laplacian_var(gray_roi: np.ndarray) -> float:
    return float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())


def _face_quality_ok(
    face,
    img: np.ndarray,
    det_thresh: float,
    min_face_frac: float,
    min_face_lap_var: float,
) -> bool:
    score = float(getattr(face, "det_score", 0.0) or 0.0)
    if score < det_thresh:
        return False

    # Bounding box size filter
    bbox = getattr(face, "bbox", None)
    if bbox is None or len(bbox) < 4:
        return False
    x1, y1, x2, y2 = bbox
    h, w = img.shape[:2]
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(w - 1, int(x2))
    y2 = min(h - 1, int(y2))
    bw = max(0, x2 - x1)
    bh = max(0, y2 - y1)
    if bw < 1 or bh < 1:
        return False
    area_frac = (bw * bh) / float(w * h)
    if area_frac < min_face_frac:
        return False

    # Blur/sharpness filter on the face ROI (grayscale)
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    lap_var = _laplacian_var(gray)
    if lap_var < min_face_lap_var:
        return False

    return True


def classify_image(
    app: FaceAnalysis,
    img: np.ndarray,
    det_thresh: float,
    min_face_frac: float,
    min_face_lap_var: float,
) -> Tuple[int, int, int, int, int]:
    """
    Returns (male_count, female_count, unknown_count, considered_faces, total_detected)
    Only faces passing quality filters are considered.
    """
    if img is None:
        return 0, 0, 0, 0, 0
    faces = app.get(img)
    male = 0
    female = 0
    unknown = 0
    considered = 0
    for f in faces:
        if not _face_quality_ok(f, img, det_thresh, min_face_frac, min_face_lap_var):
            continue

        # gender: 0 -> female, 1 -> male (as per InsightFace buffalo_l)
        g = getattr(f, "gender", None)
        if g is None:
            # Some builds expose 'sex' instead
            g = getattr(f, "sex", None)

        if g is None:
            # Can't tell; keep but mark unknown to be conservative
            considered += 1
            unknown += 1
            continue

        considered += 1
        if int(g) == 1:
            male += 1
        elif int(g) == 0:
            female += 1
        else:
            unknown += 1
    return male, female, unknown, considered, len(faces)


def decide_bucket(
    male: int,
    female: int,
    unknown: int,
    considered: int,
    *,
    strict: bool,
    min_considered: int,
) -> str:
    if considered < max(1, min_considered):
        return "uncertain_or_none"

    # If we confidently saw both genders among considered faces
    if male > 0 and female > 0:
        return "both"

    # Pure buckets
    if strict:
        if male > 0 and female == 0 and unknown == 0:
            return "male_only"
        if female > 0 and male == 0 and unknown == 0:
            return "female_only"
        return "uncertain_or_none"
    else:
        if male > 0 and female == 0:
            return "male_only"
        if female > 0 and male == 0:
            return "female_only"
        return "uncertain_or_none"


def main():
    parser = argparse.ArgumentParser(description="Categorize images by detected gender composition using InsightFace")
    parser.add_argument("--input", required=True, help="Path to directory with images")
    parser.add_argument("--mode", choices=["copy", "move"], default="copy", help="Copy or move files into buckets")
    parser.add_argument("--det-thresh", type=float, default=0.7, help="Detection score threshold (conservative)")
    parser.add_argument("--det-size", type=int, default=640, help="Detector input size (square)")
    parser.add_argument("--min-face-frac", type=float, default=0.01, help="Min face bbox area fraction of image to consider (e.g., 0.01 = 1%)")
    parser.add_argument("--min-face-lap-var", type=float, default=60.0, help="Min Laplacian variance (blur) of face ROI to consider")
    parser.add_argument("--min-considered", type=int, default=1, help="Min high-quality faces required to make a decision")
    parser.add_argument("--flip-check", action="store_true", help="Require same decision on horizontally flipped image; else mark uncertain")
    parser.add_argument("--loose", action="store_true", help="Looser bucket rules (allow unknown faces in pure buckets)")
    parser.add_argument("--verbose", action="store_true", help="Print per-image details for debugging")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N images (0 = no limit)")
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N images before processing")
    args = parser.parse_args()

    root = Path(args.input).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"Input directory not found: {root}")

    # Prepare destination buckets inside the input directory
    buckets = ["male_only", "female_only", "both", "uncertain_or_none"]
    for b in buckets:
        ensure_dir(root / b)

    # Initialize FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])  # robust attrs model
    app.prepare(ctx_id=0, det_size=(args.det_size, args.det_size))

    files = list_images(root)
    # Exclude files inside bucket folders from being re-processed
    files = [p for p in files if p.parent.name not in buckets]
    files.sort()
    if args.offset and args.offset > 0:
        files = files[args.offset :]
    if args.limit and args.limit > 0:
        files = files[: args.limit]
    total = len(files)
    print(f"Found {total} image(s) to process under {root}")

    moved = 0
    copied = 0
    summary = {b: 0 for b in buckets}
    failed: List[Path] = []

    strict = not args.loose

    for idx, fpath in enumerate(files, start=1):
        try:
            img = load_image(fpath)
            male, female, unknown, considered, total_detected = classify_image(
                app,
                img,
                args.det_thresh,
                args.min_face_frac,
                args.min_face_lap_var,
            )

            bucket = decide_bucket(
                male,
                female,
                unknown,
                considered,
                strict=strict,
                min_considered=args.min_considered,
            )

            # Optional consistency check with flipped image to reduce wrong classifications
            if args.flip_check and bucket != "uncertain_or_none":
                img_flipped = cv2.flip(img, 1)
                m2, f2, u2, c2, _ = classify_image(
                    app,
                    img_flipped,
                    args.det_thresh,
                    args.min_face_frac,
                    args.min_face_lap_var,
                )
                bucket2 = decide_bucket(
                    m2,
                    f2,
                    u2,
                    c2,
                    strict=strict,
                    min_considered=args.min_considered,
                )
                if bucket2 != bucket:
                    bucket = "uncertain_or_none"

            if args.verbose:
                print(
                    f"{fpath.name}: det_total={total_detected}, considered={considered}, male={male}, female={female}, unknown={unknown} -> {bucket}"
                )
            summary[bucket] += 1

            dest_dir = root / bucket
            dest_path = unique_dest(dest_dir / fpath.name)
            if args.mode == "move":
                shutil.move(str(fpath), str(dest_path))
                moved += 1
            else:
                shutil.copy2(str(fpath), str(dest_path))
                copied += 1

            if idx % 20 == 0 or idx == total:
                print(f"Processed {idx}/{total}...")
        except Exception as e:
            failed.append(fpath)
            print(f"Error processing {fpath}: {e}")

    print("\nSummary:")
    for b in buckets:
        print(f"  {b}: {summary[b]}")
    print(f"  copied: {copied}, moved: {moved}, failed: {len(failed)}")
    if failed:
        print("Failed files:")
        for p in failed:
            print(f"  {p}")


if __name__ == "__main__":
    main()
