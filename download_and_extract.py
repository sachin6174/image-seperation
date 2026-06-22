#!/usr/bin/env python3
import os
import sys
import shutil
import subprocess
from pathlib import Path
import cv2
import yt_dlp

def main():
    import argparse
    parser = argparse.ArgumentParser(description="YouTube Video Downloader, Frame Extractor, and Gender Separator")
    parser.add_argument("--url", default="https://www.youtube.com/watch?v=A9arc2hWNOw", help="YouTube video URL")
    parser.add_argument("--frame-step", type=int, default=1, help="Extract every N-th frame (e.g. 30 = 1 frame per second at 30fps). Set to 1 to extract ALL frames.")
    parser.add_argument("--serve", action="store_true", default=True, help="Automatically start the interactive verification server after processing")
    parser.add_argument("--no-serve", dest="serve", action="store_false", help="Do not start the interactive verification server after processing")
    parser.add_argument("--port", type=int, default=8000, help="Port to host the live verification server on")
    parser.add_argument("--offline", action="store_true", help="Force offline mode using custom face-detection + deterministic heuristics fallback")
    parser.add_argument("--detector", choices=["retinaface", "yolov8"], default="retinaface", help="Core face detection backend (retinaface or yolov8)")
    parser.add_argument("--cookies", help="Path to a cookies.txt file for YouTube authentication")
    parser.add_argument("--cookies-from-browser", help="Extract cookies from the specified browser (e.g. chrome, firefox, edge) for YouTube authentication")
    args = parser.parse_args()
    
    video_url = args.url
    frame_step = args.frame_step
    
    # 1. Download Video using yt-dlp
    print("\n--- STEP 1: Downloading video in highest quality ---")
    
    # Extract info first to get actual video title and sanitize it
    import re
    sanitized_title = "downloaded_video"
    video_title = "video"
    
    try:
        print("Fetching video information...")
        info_opts = {
            'extractor_args': {'youtube': {'player_client': ['android', 'ios']}},
            'quiet': True,
            'no_warnings': True,
            'noplaylist': True,
        }
        if args.cookies:
            info_opts['cookiefile'] = args.cookies
        elif args.cookies_from_browser:
            info_opts['cookiesfrombrowser'] = (args.cookies_from_browser,)
        with yt_dlp.YoutubeDL(info_opts) as ydl:
            info = ydl.extract_info(video_url, download=False)
            video_title = info.get('title', 'downloaded_video')
            # Sanitize filename: remove dangerous characters for Windows
            sanitized_title = re.sub(r'[\\/*?:"<>|]', "", video_title)
            sanitized_title = re.sub(r'\s+', '_', sanitized_title)
            if not sanitized_title:
                sanitized_title = "downloaded_video"
            sanitized_title = sanitized_title[:50]  # Avoid extremely long paths (Windows MAX_PATH limit)
    except Exception as e:
        print(f"Warning: Could not fetch video title: {e}. Falling back to default naming.")
        
    # Establish base directories
    base_dir = Path(__file__).parent.resolve()
    extraction_dir = base_dir / "youtube_extraction" / sanitized_title
    video_dir = extraction_dir / "video"
    extracted_frames_dir = extraction_dir / "extracted_frames"
    separated_dir = extraction_dir / "separated"
    
    # Create directories
    extraction_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    extracted_frames_dir.mkdir(parents=True, exist_ok=True)
    separated_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("    YOUTUBE DOWNLOAD, FRAME EXTRACTION & FACE SEPARATION PIPELINE")
    print("=" * 60)
    print(f"URL:          {video_url}")
    print(f"Frame Step:   {frame_step} (Extracting every {frame_step}th frame)")
    print(f"Base Folder:  {extraction_dir}")
    print("=" * 60)
        
    video_template = str(video_dir / f"{sanitized_title}.%(ext)s")
    
    ydl_opts = {
        'format': 'bestvideo+bestaudio/best',
        'merge_output_format': 'mp4',
        'outtmpl': video_template,
        'extractor_args': {'youtube': {'player_client': ['android', 'ios']}},
        'noplaylist': True,
        'quiet': False,
        'no_warnings': True,
    }
    
    if args.cookies:
        ydl_opts['cookiefile'] = args.cookies
    elif args.cookies_from_browser:
        ydl_opts['cookiesfrombrowser'] = (args.cookies_from_browser,)
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            print(f"Downloading video: '{video_title}'...")
            ydl.download([video_url])
    except Exception as e:
        print(f"Error downloading video: {e}")
        sys.exit(1)
        
    # Locate the downloaded video file (handling standard extensions)
    video_files = list(video_dir.glob(f"{sanitized_title}.*"))
    if not video_files:
        print("Error: Downloaded video file not found!")
        sys.exit(1)
        
    video_path = video_files[0]
    print(f"Video downloaded successfully: {video_path.name}")
    
    # 2. Extract original frames using OpenCV
    print("\n--- STEP 2: Extracting frames ---")
    print(f"Opening video and writing frames to: {extracted_frames_dir}")
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        sys.exit(1)
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Total video frames: {total_frames} (FPS: {fps:.2f})")
    
    frame_count = 0
    success_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % frame_step == 0:
            frame_name = f"frame_{frame_count:05d}.jpg"
            frame_out_path = extracted_frames_dir / frame_name
            
            # Write high-quality JPG frame (quality 95)
            cv2.imwrite(str(frame_out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            success_count += 1
            
        frame_count += 1
        
        if frame_count % 150 == 0 or frame_count == total_frames:
            percentage = (frame_count / total_frames) * 100 if total_frames > 0 else 0
            print(f" -> Processed {frame_count}/{total_frames} video frames ({percentage:.1f}%) | Extracted {success_count} frames")
            
    cap.release()
    print(f"Frame extraction complete! Extracted {success_count} frames (sampled at step size {frame_step}).")
    
    # 3. Separate Genders
    print("\n--- STEP 3: Separating faces by gender ---")
    print("Executing separate_faces.py on extracted frames...")
    
    separate_script = base_dir / "separate_faces.py"
    if not separate_script.exists():
        print(f"Error: Separation script not found at {separate_script}!")
        sys.exit(1)
        
    # Build command to run separate_faces.py
    cmd = [
        sys.executable,
        str(separate_script),
        "--input", str(extracted_frames_dir),
        "--output", str(separated_dir),
        "--mode", "move", # Move the files inside extraction directory to save space/time
        "--confidence", "0.80",
        "--gender-threshold", "65.0",
        "--detector", args.detector
    ]
    
    if args.serve:
        cmd.append("--serve")
        cmd.append("--port")
        cmd.append(str(args.port))
        
    if args.offline:
        cmd.append("--offline")
        cmd.append("--no-fallback")
    
    print(f"Running command: {' '.join(cmd)}")
    print("Starting face analysis, please wait...")
    
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print("\n" + "=" * 60)
        print("    PIPELINE RUN COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"    Separated Folders:   {separated_dir}")
        print(f"    Interactive Report:  {separated_dir / 'summary_report.html'}")
        print("=" * 60)
    else:
        print(f"\nError: Face separation exited with error code {result.returncode}")
        sys.exit(result.returncode)

if __name__ == "__main__":
    main()
