#!/usr/bin/env python3
import os
import sys
import subprocess
from pathlib import Path
import math

def get_video_duration(video_path):
    """Retrieve video duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path)
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return float(result.stdout.strip())
    except Exception as e:
        print(f"Warning: Could not get video duration using ffprobe: {e}")
        return None

def format_seconds(seconds):
    """Format seconds into HH:MM:SS string."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Split a long video into chunks of a specified duration (default 50 minutes) losslessly."
    )
    parser.add_argument("-v", "--video", help="Path to the input video file")
    parser.add_argument("-c", "--chunk-mins", type=float, default=50.0, help="Chunk size in minutes (default: 50)")
    parser.add_argument("-o", "--output-dir", help="Directory to save the chunks (default: <video_name>_chunks)")
    args = parser.parse_args()

    # Smart auto-detection of video if not specified
    video_path = args.video
    if not video_path:
        mp4_files = list(Path('.').glob('*.mp4'))
        # Filter out common output files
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

    chunk_seconds = int(args.chunk_mins * 60)
    if chunk_seconds <= 0:
        print("Error: Chunk size must be greater than 0.")
        sys.exit(1)

    # Establish output directory path
    output_dir = args.output_dir
    if not output_dir:
        output_dir = video_path.parent / f"{video_path.stem}_chunks"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nAnalyzing video file: {video_path.name}")
    duration = get_video_duration(video_path)
    if duration:
        print(f"Total Video Duration: {format_seconds(duration)} ({duration:.2f} seconds)")
        num_chunks = math.ceil(duration / chunk_seconds)
        print(f"Split Setting:        Every {args.chunk_mins} minutes ({chunk_seconds} seconds)")
        print(f"Expected Chunks:      {num_chunks} segment(s)")
    else:
        print(f"Split Setting:        Every {args.chunk_mins} minutes ({chunk_seconds} seconds)")

    print(f"Output Directory:     {output_dir.resolve()}")

    # Output naming pattern: <video_name>_part_001.mp4, <video_name>_part_002.mp4...
    output_pattern = output_dir / f"{video_path.stem}_part_%03d{video_path.suffix}"

    # Build segment command:
    # -f segment: use the segment muxer
    # -segment_time: target chunk duration in seconds
    # -segment_start_number 1: start file numbering at 1
    # -reset_timestamps 1: reset timestamp so each file starts at 00:00:00
    # -c copy: lossless copy without re-encoding
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-f", "segment",
        "-segment_time", str(chunk_seconds),
        "-segment_start_number", "1",
        "-reset_timestamps", "1",
        "-c", "copy",
        "-map", "0",
        str(output_pattern)
    ]

    print("\nRunning FFmpeg to split video (lossless stream copy)...")
    print(f"Executing: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    
    if result.returncode == 0:
        # List generated files
        generated_files = list(output_dir.glob(f"{video_path.stem}_part_*"))
        generated_files.sort()
        print("\n" + "=" * 60)
        print("SUCCESS: Video split successfully!")
        print(f"Total Chunks Created: {len(generated_files)}")
        print("Created files:")
        for f in generated_files:
            size_mb = f.stat().st_size / (1024 * 1024)
            print(f"  - {f.name} ({size_mb:.2f} MB)")
        print("=" * 60)
    else:
        print(f"\nError: FFmpeg process exited with code {result.returncode}")
        print(f"FFmpeg Output:\n{result.stderr}")
        sys.exit(result.returncode)

if __name__ == "__main__":
    main()
