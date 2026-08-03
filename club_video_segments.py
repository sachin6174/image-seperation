#!/usr/bin/env python3
import os
import sys
import re
import subprocess
from pathlib import Path

def timestamp_to_seconds(ts_str):
    """Convert timestamp HH:MM:SS.mmm or MM:SS.mmm to seconds (float)."""
    ts_str = ts_str.replace(',', '.')  # Normalize comma decimal separators to dot
    parts = ts_str.split(':')
    if len(parts) == 3:
        h, m, s = parts
        return float(h) * 3600 + float(m) * 60 + float(s)
    elif len(parts) == 2:
        m, s = parts
        return float(m) * 60 + float(s)
    elif len(parts) == 1:
        return float(parts[0])
    else:
        raise ValueError(f"Invalid timestamp format: {ts_str}")

def parse_durations(txt_path):
    """Parse duration ranges from text file, ignoring non-duration text."""
    segments = []
    # Match standard duration formats like HH:MM:SS.mmm or MM:SS.mmm on both sides of a dash/hyphen
    timestamp_pattern = r"(\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?|\d{1,2}:\d{2}(?:[.,]\d+)?)"
    range_pattern = re.compile(rf"{timestamp_pattern}\s*[-–—]\s*{timestamp_pattern}")
    
    with open(txt_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f, 1):
            line_str = line.strip()
            if not line_str:
                continue
            match = range_pattern.search(line_str)
            if match:
                start_str, end_str = match.groups()
                try:
                    start_sec = timestamp_to_seconds(start_str)
                    end_sec = timestamp_to_seconds(end_str)
                    if start_sec >= end_sec:
                        print(f"Warning (Line {idx}): Start time {start_str} >= End time {end_str}. Skipping.")
                        continue
                    segments.append((start_sec, end_sec, start_str, end_str))
                except Exception as e:
                    print(f"Warning (Line {idx}): Parse error on '{line_str}': {e}")
            else:
                # Silently ignore non-duration text lines
                pass
    return segments

def check_has_audio(video_path):
    """Check if the video has an audio stream using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=codec_name",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path)
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return bool(result.stdout.strip())
    except Exception as e:
        print(f"Warning: Failed to check audio streams using ffprobe ({e}). Assuming no audio.")
        return False

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Extract video segments separately AND merge them into a single file."
    )
    parser.add_argument("-f", "--folder", help="Path to the directory containing video and durations txt")
    parser.add_argument("-v", "--video", help="Path to the input video file")
    parser.add_argument("-d", "--durations", help="Path to the txt file containing durations")
    parser.add_argument("-o", "--output-dir", help="Directory to save extracted clips (default: <video_name>_clips)")
    parser.add_argument("-m", "--merged-file", help="Path to the final merged output file (default: saved inside the output clips folder)")
    args = parser.parse_args()

    # Determine work directory
    work_dir = Path('.')
    if args.folder:
        work_dir = Path(args.folder)
        if not work_dir.exists() or not work_dir.is_dir():
            print(f"Error: Folder does not exist or is not a directory: {work_dir}")
            sys.exit(1)
        print(f"Working in directory: {work_dir.resolve()}")

    # Find video
    video_path = args.video
    if not video_path:
        mp4_files = list(work_dir.glob('*.mp4'))
        # Exclude common naming patterns to avoid self-reference
        mp4_files = [f for f in mp4_files if not f.name.endswith('_clubbed.mp4') and 'segment_' not in f.name]
        if len(mp4_files) == 1:
            video_path = mp4_files[0]
            print(f"Auto-detected input video: {video_path}")
        elif len(mp4_files) > 1:
            print(f"Error: Multiple .mp4 files found in directory '{work_dir}'. Please specify one using --video.")
            sys.exit(1)
        else:
            print(f"Error: No video file specified and no .mp4 file found in directory '{work_dir}'.")
            sys.exit(1)
    else:
        video_path = Path(video_path)

    # Find durations text
    durations_path = args.durations
    if not durations_path:
        txt_files = list(work_dir.glob('*.txt'))
        txt_files = [f for f in txt_files if f.name.lower() not in ('requirements.txt', 'license.txt')]
        if len(txt_files) == 1:
            durations_path = txt_files[0]
            print(f"Auto-detected durations file: {durations_path}")
        elif len(txt_files) > 1:
            # Check for name containing 'duration'
            dur_files = [f for f in txt_files if 'duration' in f.name.lower()]
            if len(dur_files) == 1:
                durations_path = dur_files[0]
                print(f"Auto-detected durations file: {durations_path}")
            else:
                print(f"Error: Multiple .txt files found in directory '{work_dir}'. Please specify one using --durations.")
                sys.exit(1)
        else:
            print(f"Error: No durations file specified and no .txt file found in directory '{work_dir}'.")
            sys.exit(1)
    else:
        durations_path = Path(durations_path)

    # Validate file existences
    if not video_path.exists():
        temp_path = work_dir / video_path
        if temp_path.exists():
            video_path = temp_path
        else:
            print(f"Error: Video file not found: {video_path}")
            sys.exit(1)
            
    if not durations_path.exists():
        temp_path = work_dir / durations_path
        if temp_path.exists():
            durations_path = temp_path
        else:
            print(f"Error: Durations file not found: {durations_path}")
            sys.exit(1)

    # Determine default output directory
    output_dir = args.output_dir
    if not output_dir:
        output_dir = video_path.parent / f"{video_path.stem}_clips"
    else:
        output_dir = Path(output_dir)

    # Put the clubbed file INSIDE the output clips directory by default
    merged_file = args.merged_file
    if not merged_file:
        merged_file = output_dir / f"{video_path.stem}_clubbed.mp4"
    else:
        merged_file = Path(merged_file)

    print(f"Loading durations from {durations_path}...")
    segments = parse_durations(durations_path)
    if not segments:
        print("Error: No valid duration ranges found in the durations file.")
        sys.exit(1)

    print(f"Parsed {len(segments)} segment(s) to process.")

    print("\nAnalyzing video streams...")
    has_audio = check_has_audio(video_path)
    print(f"Video has audio stream: {has_audio}")

    # Step 1: Extract each segment separately
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[STEP 1] Extracting clips separately into directory: {output_dir.resolve()}")
    
    extracted_clips = []
    
    for idx, (start, end, start_str, end_str) in enumerate(segments, 1):
        safe_start = start_str.replace(':', '-')
        safe_end = end_str.replace(':', '-')
        clip_name = f"segment_{idx:02d}_{safe_start}_{safe_end}.mp4"
        clip_path = output_dir / clip_name
        duration = end - start
        
        print(f"\nExtracting Segment {idx:02d}/{len(segments)}: {start_str} -> {end_str} ({duration:.3f}s)")
        
        # Placing -ss and -to AFTER -i ensures output seeking and 100% exact frame boundaries
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-ss", start_str,
            "-to", end_str,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "veryfast",
            "-crf", "23",
            "-fps_mode", "passthrough"
        ]
        if has_audio:
            cmd.extend([
                "-c:a", "aac",
                "-b:a", "192k"
            ])
        cmd.append(str(clip_path))
        
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if result.returncode == 0:
            print(f"SUCCESS: Saved clip to {clip_path.name}")
            extracted_clips.append(clip_path)
        else:
            print(f"ERROR: Failed to extract segment {idx:02d}. FFmpeg Error:\n{result.stderr}")

    # Step 2: Merge the segments into a single file
    if len(extracted_clips) == len(segments):
        print(f"\n[STEP 2] Merging all {len(extracted_clips)} segments into a single file...")
        print("Using direct filter_complex to ensure perfect audio-video synchronization and no boundary gaps.")
        
        # Build filter_complex string:
        # Note: trim/atrim filter start/end options strictly require float seconds, not HH:MM:SS format.
        filter_parts = []
        concat_inputs = []
        for i, (start, end, start_str, end_str) in enumerate(segments):
            filter_parts.append(f"[0:v]trim=start={start}:end={end},setpts=PTS-STARTPTS[v{i}]")
            concat_inputs.append(f"[v{i}]")
            if has_audio:
                filter_parts.append(f"[0:a]atrim=start={start}:end={end},asetpts=PTS-STARTPTS[a{i}]")
                concat_inputs.append(f"[a{i}]")
        
        v_count = 1
        a_count = 1 if has_audio else 0
        concat_inputs_str = "".join(concat_inputs)
        if has_audio:
            filter_parts.append(f"{concat_inputs_str}concat=n={len(segments)}:v={v_count}:a={a_count}[outv][outa]")
        else:
            filter_parts.append(f"{concat_inputs_str}concat=n={len(segments)}:v={v_count}:a={a_count}[outv]")
        
        filter_complex = ";\n".join(filter_parts)
        filter_file = work_dir / "ffmpeg_filter.txt"
        
        try:
            filter_file.write_text(filter_complex, encoding='utf-8')
            cmd_merge = [
                "ffmpeg", "-y",
                "-i", str(video_path),
                "-filter_complex_script", str(filter_file.resolve()),
                "-map", "[outv]"
            ]
            if has_audio:
                cmd_merge.extend(["-map", "[outa]"])
            cmd_merge.extend([
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23",
                "-fps_mode", "passthrough"
            ])
            if has_audio:
                cmd_merge.extend(["-c:a", "aac", "-b:a", "192k"])
            cmd_merge.append(str(merged_file))
            
            print(f"Executing: {' '.join(cmd_merge)}")
            result_merge = subprocess.run(cmd_merge, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if result_merge.returncode == 0:
                print("\n" + "=" * 60)
                print("SUCCESS: Both operations completed successfully!")
                print(f"1. Individual Clips Directory: {output_dir.resolve()}")
                print(f"2. Merged Output File:         {merged_file.resolve()}")
                print("=" * 60)
            else:
                print(f"ERROR: Failed to merge clips. FFmpeg Error:\n{result_merge.stderr}")
                sys.exit(result_merge.returncode)
        finally:
            if filter_file.exists():
                filter_file.unlink()
    else:
        print("\nWarning: Some clips failed to extract. Skipping the merge step.")

if __name__ == "__main__":
    main()
