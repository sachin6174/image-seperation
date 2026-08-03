#!/usr/bin/env python3
import os
import sys

# Reconfigure stdout/stderr to UTF-8 to prevent emoji print crashes on Windows console
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import subprocess
from pathlib import Path
import cv2
import numpy as np
from deepface import DeepFace

def seconds_to_timestamp(sec):
    """Format seconds into HH:MM:SS.mmm string."""
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms >= 1000:
        s += 1
        ms -= 1000
    if s >= 60:
        m += 1
        s -= 60
    if m >= 60:
        h += 1
        m -= 60
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

def get_yolov8_model():
    """Find and load the YOLOv8 face detection model if available in the workspace."""
    from pathlib import Path
    try:
        from ultralytics import YOLO
    except ImportError:
        return None

    # Check common locations for the weights
    paths = ["yolov8n-face.pt", "image-seperation/yolov8n-face.pt"]
    for p in paths:
        path_obj = Path(p)
        if path_obj.exists():
            try:
                model = YOLO(str(path_obj))
                return model
            except Exception:
                pass
    return None

def detect_faces_yolo(yolo_model, frame):
    """Detect faces using YOLOv8-face and return list of bounding boxes (x, y, w, h)."""
    results = yolo_model(frame, verbose=False)
    boxes_out = []
    if not results or len(results) == 0:
        return boxes_out
        
    boxes = results[0].boxes
    if boxes is None:
        return boxes_out
        
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0].item())
        if conf >= 0.40:  # Conf threshold for face detection
            w = x2 - x1
            h = y2 - y1
            boxes_out.append((x1, y1, w, h))
    return boxes_out

def bootstrap_reference(video_path: Path, output_ref_path: Path, yolo_model):
    """Scan the video to automatically extract the first high-confidence female face crop as a reference."""
    if yolo_model:
        print(f"Auto-extracting Sadhana's reference face from the video: {video_path.name} using YOLOv8...")
    else:
        print(f"Auto-extracting Sadhana's reference face from the video: {video_path.name} using Haar Cascade...")
        
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("Error: Cannot open video to extract reference face.")
        sys.exit(1)

    face_cascade = None
    if not yolo_model:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_step = int(video_fps * 0.5) # Check every 0.5 seconds
    
    frame_idx = 0
    found = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx % frame_step == 0:
            current_time = frame_idx / video_fps
            
            # Detect faces using selected model
            if yolo_model:
                faces = detect_faces_yolo(yolo_model, frame)
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(80, 80))
            
            if len(faces) > 0:
                h_img, w_img = frame.shape[:2]
                for (x, y, w, h) in faces:
                    x1 = max(0, x - int(w * 0.15))
                    y1 = max(0, y - int(h * 0.15))
                    x2 = min(w_img, x + w + int(w * 0.15))
                    y2 = min(h_img, y + h + int(h * 0.15))
                    
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                        
                    try:
                        # Classify gender to verify it is female
                        analysis = DeepFace.analyze(
                            img_path=crop, 
                            actions=['gender'],
                            enforce_detection=False,
                            detector_backend="skip"
                        )
                        if isinstance(analysis, list):
                            analysis = analysis[0]
                            
                        gender_dict = analysis.get('gender', {})
                        woman_prob = float(gender_dict.get('Woman', 0.0) or gender_dict.get('Female', 0.0))
                        
                        if woman_prob > 85.0:
                            print(f"   -> Success: Extracted reference face from video at {seconds_to_timestamp(current_time)} (confidence: {woman_prob:.1f}%)")
                            cv2.imwrite(str(output_ref_path), crop)
                            found = True
                            break
                    except Exception:
                        pass
                if found:
                    break
        frame_idx += 1
        
    cap.release()
    if not found:
        print("Error: Could not automatically detect a female face in the video to use as a reference.")
        sys.exit(1)

def get_cosine_distance(a, b):
    """Calculate the cosine distance between two vectors."""
    a = np.array(a)
    b = np.array(b)
    return 1.0 - (np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def merge_intervals(timestamps, fps_interval, max_gap_seconds=2.0):
    """Merge detected frame timestamps into continuous timeline ranges."""
    if not timestamps:
        return []
    
    sorted_ts = sorted(timestamps)
    intervals = []
    
    start_t = sorted_ts[0]
    prev_t = sorted_ts[0]
    
    for t in sorted_ts[1:]:
        if t - prev_t <= max_gap_seconds:
            prev_t = t
        else:
            intervals.append((start_t, prev_t + fps_interval))
            start_t = t
            prev_t = t
            
    intervals.append((start_t, prev_t + fps_interval))
    return intervals

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Detect and extract frames where actress Sadhana appears in a video."
    )
    parser.add_argument("-v", "--video", help="Path to the input video file")
    parser.add_argument("-r", "--reference", help="Path to Sadhana reference portrait (default: sadhana_ref.jpg)")
    parser.add_argument("-o", "--output-dir", help="Folder to save extracted frames (default: <video_name>_sadhana_frames)")
    parser.add_argument("-s", "--step", type=int, default=2, help="Check every N-th frame. Set to 1 to check EVERY single frame (default: 2)")
    parser.add_argument("-t", "--threshold", type=float, default=0.45, help="Cosine distance threshold for VGG-Face match (default: 0.45)")
    args = parser.parse_args()

    # Smart auto-detection of video
    video_path = args.video
    if not video_path:
        mp4_files = list(Path('.').glob('*.mp4'))
        mp4_files = [f for f in mp4_files if not f.name.endswith('_clubbed.mp4') and 'segment_' not in f.name and '_part_' not in f.name]
        if len(mp4_files) == 1:
            video_path = mp4_files[0]
            print(f"Auto-detected input video: {video_path}")
        elif len(mp4_files) > 1:
            print("Error: Multiple .mp4 files found in current directory. Please specify one using --video.")
            sys.exit(1)
        else:
            print("Error: No input video file specified and no .mp4 file found in current directory.")
            sys.exit(1)
    else:
        video_path = Path(video_path)

    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)

    # Initialize face detection models
    yolo_model = get_yolov8_model()
    face_cascade = None
    if yolo_model:
        print("Using YOLOv8-face for highly accurate face detection.")
    else:
        print("YOLOv8 weights not found. Falling back to OpenCV Haar Cascade for face detection.")
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        if face_cascade.empty():
            print("Error: OpenCV Haar cascade file not found. Face pre-filtering might fail.")
            sys.exit(1)

    # Reference image path setup
    ref_path = args.reference
    if not ref_path:
        ref_path = Path("sadhana_ref.jpg")
    else:
        ref_path = Path(ref_path)

    # Check if reference image exists, if not bootstrap it from the video!
    if not ref_path.exists():
        bootstrap_reference(video_path, ref_path, yolo_model)

    # Output frames directory setup
    output_dir = args.output_dir
    if not output_dir:
        output_dir = video_path.parent / f"{video_path.stem}_sadhana_frames"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n1. Generating reference face embedding for Sadhana using VGG-Face...")
    try:
        ref_embeddings = DeepFace.represent(
            img_path=str(ref_path), 
            model_name="VGG-Face", 
            enforce_detection=True
        )
        sadhana_emb = ref_embeddings[0]['embedding']
        print("   Reference face embedding generated successfully.")
    except Exception as e:
        print(f"   Warning: Could not detect face in reference image with VGG-Face default detector: {e}")
        print("   Retrying with enforce_detection=False...")
        try:
            ref_embeddings = DeepFace.represent(
                img_path=str(ref_path), 
                model_name="VGG-Face", 
                enforce_detection=False
            )
            sadhana_emb = ref_embeddings[0]['embedding']
            print("   Reference embedding generated successfully (without strict detection).")
        except Exception as ex:
            print(f"   Error generating reference embedding: {ex}")
            sys.exit(1)

    # Open video
    print(f"\n2. Processing video file: {video_path.name}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    duration_sec = total_frames / video_fps
    
    print(f"   Video Frame Rate: {video_fps:.2f} FPS")
    print(f"   Total Frames:     {total_frames}")
    print(f"   Duration:         {seconds_to_timestamp(duration_sec)} ({duration_sec:.2f}s)")
    print(f"   Sampling Step:    Every {args.step} frame(s)")

    matching_timestamps = []
    
    frame_idx = 0
    processed_count = 0
    match_count = 0

    print(f"\n   Scanning video frames and writing matches to {output_dir.name}...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % args.step == 0:
            current_time = frame_idx / video_fps
            processed_count += 1
            
            # Detect faces
            if yolo_model:
                faces = detect_faces_yolo(yolo_model, frame)
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
            
            # If faces exist, execute deep face matching
            if len(faces) > 0:
                h_img, w_img = frame.shape[:2]
                is_match_in_frame = False
                
                for (x, y, w, h) in faces:
                    x1 = max(0, x - int(w * 0.1))
                    y1 = max(0, y - int(h * 0.1))
                    x2 = min(w_img, x + w + int(w * 0.1))
                    y2 = min(h_img, y + h + int(h * 0.1))
                    
                    cropped_face = frame[y1:y2, x1:x2]
                    if cropped_face.size == 0:
                        continue
                        
                    try:
                        # Extract embedding of the face crop
                        rep = DeepFace.represent(
                            img_path=cropped_face, 
                            model_name="VGG-Face", 
                            enforce_detection=False,
                            detector_backend="skip"
                        )
                        if rep:
                            face_emb = rep[0]['embedding']
                            dist = get_cosine_distance(sadhana_emb, face_emb)
                            
                            # Match found
                            if dist < args.threshold:
                                is_match_in_frame = True
                                break
                    except Exception:
                        pass
                
                # If Sadhana was detected, save the full frame as an image
                if is_match_in_frame:
                    matching_timestamps.append(current_time)
                    match_count += 1
                    
                    # Formatting safe filename
                    ts_str = seconds_to_timestamp(current_time).replace(':', '-')
                    frame_filename = f"sadhana_frame_{frame_idx:06d}_{ts_str}.jpg"
                    frame_filepath = output_dir / frame_filename
                    
                    # Write frame
                    cv2.imwrite(str(frame_filepath), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    
            # Show progress
            if processed_count % 50 == 0 or frame_idx >= total_frames - args.step:
                pct = (frame_idx / total_frames) * 100
                print(f"   -> Progress: {pct:.1f}% | Checked {processed_count} frames | Extracted {match_count} match frames")

        frame_idx += 1

    cap.release()
    print("\n   Scanning and extraction completed.")

    # Merge matching frame timestamps into timeline ranges and save log
    print(f"\n3. Saving timeline log...")
    sample_interval = args.step / video_fps
    intervals = merge_intervals(matching_timestamps, sample_interval, max_gap_seconds=2.0)
    
    log_output_path = output_dir / "sadhana_timeline.txt"
    with open(log_output_path, 'w', encoding='utf-8') as f:
        for start, end in intervals:
            f.write(f"{seconds_to_timestamp(start)} - {seconds_to_timestamp(end)}\n")

    print("\n" + "=" * 60)
    print("SUCCESS: Extraction completed!")
    print(f"Total Frames Checked:   {processed_count}")
    print(f"Frames Extracted:       {match_count} images saved to folder.")
    print(f"Frames Directory:       {output_dir.resolve()}")
    print(f"Timeline Log Saved:     {log_output_path.resolve()}")
    print("=" * 60)

if __name__ == "__main__":
    main()
