#!/usr/bin/env python3
import os
import sys
import shutil
import time
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from deepface import DeepFace

# List of supported image extensions
SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.tif'}

def load_image(path: Path) -> np.ndarray:
    """Robust image loading that handles spaces and unicode characters on macOS/Windows."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"Error loading image {path.name}: {e}")
        return None

def robust_move(src: Path, dst: Path):
    """Moves a file robustly, handling Windows locks, permissions, and cross-device limits."""
    if not src.exists():
        raise FileNotFoundError(f"Source file does not exist: {src}")
    
    # If src and dst are the same, do nothing
    if src.resolve() == dst.resolve():
        return
        
    # Try standard move first
    for attempt in range(5):
        try:
            shutil.move(str(src), str(dst))
            return
        except PermissionError:
            if attempt == 4:
                # Try fallback: copy then delete with a tiny delay
                try:
                    shutil.copy2(str(src), str(dst))
                    time.sleep(0.1)
                    os.remove(str(src))
                    return
                except Exception:
                    raise
            time.sleep(0.2)  # Wait for process locks to release
        except Exception:
            if attempt == 4:
                raise
            time.sleep(0.2)

def is_safe_path(base_dir: Path, path: Path) -> bool:
    """Verifies that a target path resides strictly within the base_dir to prevent path traversal."""
    try:
        base = os.path.abspath(base_dir)
        target = os.path.abspath(path)
        return target.startswith(base + os.sep) or target == base
    except Exception:
        return False

def enhance_image(img: np.ndarray) -> np.ndarray:
    """Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) and sharpening to improve face detection."""
    if img is None:
        return None
    try:
        # Convert to LAB color space to isolate brightness (L channel)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to the L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        
        # Merge back and convert to BGR
        enhanced_lab = cv2.merge((cl, a, b))
        enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        
        # Apply a subtle unsharp mask to improve features
        gaussian = cv2.GaussianBlur(enhanced_bgr, (0, 0), 2.0)
        sharpened = cv2.addWeighted(enhanced_bgr, 1.5, gaussian, -0.5, 0)
        return sharpened
    except Exception:
        return img

def rotate_image(img: np.ndarray, angle: int) -> np.ndarray:
    """Rotates image by 90, 180, or 270 degrees clockwise."""
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img

def _run_deepface_analyze(img: np.ndarray, detector: str) -> list:
    """Helper to run the DeepFace analyze call safely."""
    try:
        results = DeepFace.analyze(
            img_path=img,
            actions=['gender'],
            enforce_detection=True,
            detector_backend=detector,
            align=True,
            expand_percentage=15
        )
        # Normalize result to list of dicts
        if isinstance(results, dict):
            results = [results]
        return results
    except ValueError as e:
        err_msg = str(e).lower()
        if "face could not be detected" in err_msg or "face not found" in err_msg:
            return []
        raise e
    except Exception:
        return []

def analyze_image_faces(img: np.ndarray, img_path: Path, detector: str) -> tuple:
    """
    Analyze faces in the image using a specific detector backend.
    Checks original, enhanced, and rotated variations to maximize accuracy.
    Returns: (results_list, angle_used)
    """
    # 1. Standard pass
    results = _run_deepface_analyze(img, detector)
    if len(results) > 0:
        return results, 0
        
    # 2. Enhanced image pass
    enhanced = enhance_image(img)
    results = _run_deepface_analyze(enhanced, detector)
    if len(results) > 0:
        return results, 0
        
    # 3. Rotation fallbacks (90, 180, 270 degrees)
    for angle in [90, 180, 270]:
        rotated = rotate_image(img, angle)
        results = _run_deepface_analyze(rotated, detector)
        if len(results) > 0:
            return results, angle
            
        # 4. Rotated + Enhanced
        rotated_enhanced = enhance_image(rotated)
        results = _run_deepface_analyze(rotated_enhanced, detector)
        if len(results) > 0:
            return results, angle
            
    return [], 0

def classify_gender_composition(results: list, min_face_size: int, min_face_conf: float, gender_threshold: float, strict: bool) -> tuple:
    """
    Classify the gender composition of the detected faces.
    Returns: (male_count, female_count, ignored_count, uncertain_count)
    """
    males = 0
    females = 0
    ignored = 0
    uncertain = 0
    
    for face in results:
        # 1. Check face dimensions to ignore tiny background noise/faces
        region = face.get('region', {})
        w = region.get('w', 0)
        h = region.get('h', 0)
        if w < min_face_size or h < min_face_size:
            ignored += 1
            continue
            
        # 2. Check face confidence score (if returned by detector)
        face_confidence = face.get('face_confidence', 1.0)
        if face_confidence < min_face_conf:
            ignored += 1
            continue
            
        # 3. Predict gender
        gender_dict = face.get('gender', {})
        woman_prob = 0.0
        man_prob = 0.0
        for k, v in gender_dict.items():
            if k.lower() in ['woman', 'female']:
                woman_prob = float(v)
            elif k.lower() in ['man', 'male']:
                man_prob = float(v)
                
        # 4. Apply confidence threshold
        max_prob = max(woman_prob, man_prob)
        if woman_prob >= gender_threshold:
            females += 1
        elif man_prob >= gender_threshold:
            males += 1
        elif max_prob >= 50.0:
            # Borderline classification (e.g. between 50% and gender_threshold)
            uncertain += 1
        else:
            # Low confidence split
            if not strict:
                # Assign to highest probability
                if woman_prob > man_prob:
                    females += 1
                else:
                    males += 1
            else:
                ignored += 1
                
    return males, females, ignored, uncertain

def generate_html_report(report_path: Path, stats: dict, files_records: list):
    """Generates a premium glassmorphism HTML gallery and dashboard for visual verification."""
    
    # Sort files_records by filename
    files_records.sort(key=lambda x: x['filename'])
    
    # Build HTML elements dynamically
    cards_html = []
    for rec in files_records:
        rel_src = rec['rel_path']  # e.g., 'male/image.jpg'
        category = rec['category']
        detector = rec['detector']
        faces_found = rec['faces_found']
        details = rec['details']
        
        # Color coding for badge
        badge_cls = {
            'male': 'badge-male',
            'female': 'badge-female',
            'both_male_and_female': 'badge-both',
            'no_human_face': 'badge-noface',
            'uncertain': 'badge-uncertain'
        }.get(category, 'badge-neutral')
        
        category_name = {
            'male': 'Male Only',
            'female': 'Female Only',
            'both_male_and_female': 'Both Genders',
            'no_human_face': 'No Face',
            'uncertain': 'Uncertain'
        }.get(category, category)

        card = f"""
        <div class="image-card" data-category="{category}" data-filename="{rec['filename'].lower()}">
            <div class="card-image-container">
                <img src="{rel_src}" alt="{rec['filename']}" loading="lazy" />
                <span class="category-badge {badge_cls}">{category_name}</span>
            </div>
            <div class="card-details">
                <h3>{rec['filename']}</h3>
                <div class="card-meta">
                    <span>Detector: <strong>{detector}</strong></span>
                    <span>Faces: <strong>{faces_found}</strong></span>
                </div>
                <p class="card-desc">{details}</p>
                <div class="card-actions">
                    <button class="action-btn" onclick="openMoveMenu(event, '{rec['filename']}', '{category}')">Move Category ⚙️</button>
                </div>
            </div>
        </div>
        """
        cards_html.append(card)
        
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Face Separation Visual Verification</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-color: #0f111a;
            --card-bg: rgba(25, 28, 41, 0.65);
            --border-color: rgba(255, 255, 255, 0.08);
            --text-color: #e2e8f0;
            --text-muted: #94a3b8;
            --primary: #6366f1;
            --male-color: #38bdf8;
            --female-color: #ec4899;
            --both-color: #10b981;
            --noface-color: #64748b;
            --uncertain-color: #f59e0b;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            font-family: 'Outfit', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-color);
            min-height: 100vh;
            padding: 2rem;
            line-height: 1.5;
        }}

        header {{
            max-width: 1400px;
            margin: 0 auto 2.5rem auto;
            text-align: center;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(236, 72, 153, 0.15));
            border: 1px solid var(--border-color);
            padding: 2.5rem;
            border-radius: 24px;
            backdrop-filter: blur(12px);
        }}

        header h1 {{
            font-size: 2.8rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            background: linear-gradient(to right, #38bdf8, #818cf8, #ec4899);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }}

        header p {{
            color: var(--text-muted);
            font-size: 1.1rem;
            font-weight: 300;
        }}

        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1.25rem;
            max-width: 1400px;
            margin: 0 auto 2.5rem auto;
        }}

        .stat-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 20px;
            padding: 1.5rem;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            backdrop-filter: blur(12px);
            position: relative;
            overflow: hidden;
        }}

        .stat-card::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 4px;
            background: var(--primary);
            opacity: 0.5;
        }}

        .stat-card.stat-male::before {{ background: var(--male-color); }}
        .stat-card.stat-female::before {{ background: var(--female-color); }}
        .stat-card.stat-both::before {{ background: var(--both-color); }}
        .stat-card.stat-noface::before {{ background: var(--noface-color); }}
        .stat-card.stat-uncertain::before {{ background: var(--uncertain-color); }}

        .stat-card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 12px 20px rgba(0, 0, 0, 0.3), 0 0 0 1px rgba(255, 255, 255, 0.15);
        }}

        .stat-card h2 {{
            font-size: 2.5rem;
            font-weight: 800;
            margin-bottom: 0.25rem;
        }}

        .stat-card .label {{
            font-size: 0.9rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
        }}

        /* Filters and Search Bar */
        .controls-container {{
            max-width: 1400px;
            margin: 0 auto 2rem auto;
            display: flex;
            flex-wrap: wrap;
            gap: 1rem;
            justify-content: space-between;
            align-items: center;
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            padding: 1.25rem;
            border-radius: 20px;
            backdrop-filter: blur(12px);
        }}

        .tab-buttons {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}

        .btn {{
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border-color);
            color: var(--text-color);
            padding: 0.6rem 1.2rem;
            border-radius: 12px;
            cursor: pointer;
            font-family: inherit;
            font-weight: 600;
            font-size: 0.9rem;
            transition: all 0.2s ease;
        }}

        .btn:hover {{
            background: rgba(255, 255, 255, 0.1);
        }}

        .btn.active {{
            background: var(--primary);
            border-color: var(--primary);
            color: white;
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);
        }}

        .search-wrapper {{
            position: relative;
            min-width: 280px;
        }}

        .search-input {{
            width: 100%;
            background: rgba(0, 0, 0, 0.2);
            border: 1px solid var(--border-color);
            color: var(--text-color);
            padding: 0.6rem 1.2rem;
            border-radius: 12px;
            font-family: inherit;
            font-size: 0.9rem;
            outline: none;
            transition: all 0.2s ease;
        }}

        .search-input:focus {{
            border-color: var(--primary);
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.2);
        }}

        /* Image Grid */
        .image-grid {{
            max-width: 1400px;
            margin: 0 auto;
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
            gap: 1.5rem;
        }}

        .image-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 20px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            backdrop-filter: blur(12px);
        }}

        .image-card:hover {{
            transform: scale(1.03);
            box-shadow: 0 15px 30px rgba(0, 0, 0, 0.4);
            border-color: rgba(255, 255, 255, 0.15);
        }}

        .card-image-container {{
            position: relative;
            width: 100%;
            padding-top: 100%; /* 1:1 Aspect Ratio */
            background-color: #05060a;
            overflow: hidden;
        }}

        .card-image-container img {{
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            object-fit: cover;
            transition: transform 0.5s ease;
        }}

        .image-card:hover .card-image-container img {{
            transform: scale(1.08);
        }}

        .category-badge {{
            position: absolute;
            top: 12px;
            right: 12px;
            padding: 0.4rem 0.8rem;
            border-radius: 8px;
            font-size: 0.75rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.3);
            backdrop-filter: blur(4px);
        }}

        .badge-male {{ background: rgba(56, 189, 248, 0.85); color: #fff; }}
        .badge-female {{ background: rgba(236, 72, 153, 0.85); color: #fff; }}
        .badge-both {{ background: rgba(16, 185, 129, 0.85); color: #fff; }}
        .badge-noface {{ background: rgba(100, 116, 139, 0.85); color: #fff; }}
        .badge-uncertain {{ background: rgba(245, 158, 11, 0.85); color: #fff; box-shadow: 0 0 10px rgba(245, 158, 11, 0.5); }}

        .card-details {{
            padding: 1.25rem;
            display: flex;
            flex-direction: column;
            flex-grow: 1;
        }}

        .card-details h3 {{
            font-size: 1.05rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}

        .card-meta {{
            display: flex;
            justify-content: space-between;
            font-size: 0.8rem;
            color: var(--text-muted);
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 0.6rem;
            margin-bottom: 0.6rem;
        }}

        .card-meta strong {{
            color: var(--text-color);
        }}

        .card-desc {{
            font-size: 0.8rem;
            color: var(--text-muted);
            line-height: 1.4;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
            margin-bottom: 0.5rem;
        }}

        .card-actions {{
            margin-top: auto;
            padding-top: 0.6rem;
            display: flex;
            justify-content: flex-end;
            border-top: 1px solid rgba(255,255,255,0.05);
        }}

        .action-btn {{
            background: rgba(99, 102, 241, 0.1);
            border: 1px solid rgba(99, 102, 241, 0.25);
            color: #818cf8;
            padding: 0.4rem 0.8rem;
            border-radius: 8px;
            cursor: pointer;
            font-size: 0.75rem;
            font-weight: 600;
            transition: all 0.2s ease;
        }}

        .action-btn:hover {{
            background: var(--primary);
            color: #fff;
            box-shadow: 0 4px 10px rgba(99, 102, 241, 0.3);
        }}

        .move-menu {{
            position: absolute;
            z-index: 100;
            background: #151724;
            border: 1px solid var(--border-color);
            border-radius: 12px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.5);
            padding: 0.5rem;
            display: flex;
            flex-direction: column;
            gap: 0.25rem;
            min-width: 190px;
            backdrop-filter: blur(8px);
        }}

        .move-menu-header {{
            font-size: 0.7rem;
            color: var(--text-muted);
            padding: 0.25rem 0.5rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            border-bottom: 1px solid rgba(255,255,255,0.08);
            margin-bottom: 0.25rem;
        }}

        .move-menu button {{
            background: transparent;
            border: none;
            color: var(--text-color);
            padding: 0.5rem;
            text-align: left;
            border-radius: 6px;
            cursor: pointer;
            font-family: inherit;
            font-size: 0.8rem;
            font-weight: 500;
            transition: all 0.2s ease;
        }}

        .move-menu button:hover {{
            background: rgba(255, 255, 255, 0.06);
            color: #fff;
        }}

        .no-results {{
            grid-column: 1 / -1;
            text-align: center;
            padding: 4rem 2rem;
            color: var(--text-muted);
            font-size: 1.2rem;
            font-weight: 300;
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 20px;
            backdrop-filter: blur(12px);
        }}

        /* Lightbox modal */
        .lightbox {{
            display: none;
            position: fixed;
            z-index: 1000;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(5, 6, 10, 0.95);
            backdrop-filter: blur(10px);
            align-items: center;
            justify-content: center;
            cursor: zoom-out;
        }}

        .lightbox img {{
            max-width: 90%;
            max-height: 90%;
            border-radius: 12px;
            box-shadow: 0 20px 50px rgba(0,0,0,0.6);
            border: 1px solid var(--border-color);
        }}

        /* Toast feedback */
        .toast {{
            position: fixed;
            bottom: 24px;
            right: 24px;
            background: #10b981;
            color: #fff;
            padding: 0.8rem 1.6rem;
            border-radius: 12px;
            font-weight: 600;
            font-size: 0.9rem;
            box-shadow: 0 8px 24px rgba(16, 185, 129, 0.3);
            z-index: 1100;
            transform: translateY(100px);
            opacity: 0;
            transition: all 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        }}

        .toast.show {{
            transform: translateY(0);
            opacity: 1;
        }}

        @media (max-width: 768px) {{
            body {{ padding: 1rem; }}
            header {{ padding: 1.5rem; }}
            header h1 {{ font-size: 2rem; }}
            .controls-container {{ flex-direction: column; align-items: stretch; }}
            .search-wrapper {{ min-width: 100%; }}
        }}
    </style>
</head>
<body>

    <header>
        <h1>Separation Visual Gallery</h1>
        <p>Sorted with DeepFace (RetinaFace + MTCNN fallbacks) &bull; {stats['total']} total images processed</p>
    </header>

    <div class="stats-grid">
        <div class="stat-card">
            <h2>{stats['total']}</h2>
            <span class="label">Total Images</span>
        </div>
        <div class="stat-card stat-male">
            <h2>{stats['male']}</h2>
            <span class="label">Male Only</span>
        </div>
        <div class="stat-card stat-female">
            <h2>{stats['female']}</h2>
            <span class="label">Female Only</span>
        </div>
        <div class="stat-card stat-both">
            <h2>{stats['both']}</h2>
            <span class="label">Both Genders</span>
        </div>
        <div class="stat-card stat-noface">
            <h2>{stats['no_face']}</h2>
            <span class="label">No Face</span>
        </div>
        <div class="stat-card stat-uncertain">
            <h2>{stats.get('uncertain', 0)}</h2>
            <span class="label">Uncertain</span>
        </div>
    </div>

    <div class="controls-container">
        <div class="tab-buttons">
            <button class="btn active" onclick="filterCategory('all')">All Images</button>
            <button class="btn" onclick="filterCategory('male')">Male Only</button>
            <button class="btn" onclick="filterCategory('female')">Female Only</button>
            <button class="btn" onclick="filterCategory('both_male_and_female')">Both Genders</button>
            <button class="btn" onclick="filterCategory('no_human_face')">No Human Face</button>
            <button class="btn" onclick="filterCategory('uncertain')">Uncertain</button>
        </div>
        <div class="search-wrapper">
            <input type="text" id="searchInput" class="search-input" placeholder="Search by image filename..." oninput="handleSearch()" />
        </div>
    </div>

    <div class="image-grid" id="imageGrid">
        {"".join(cards_html)}
        <div id="noResults" class="no-results" style="display: none;">
            No images match your search or filter criteria.
        </div>
    </div>

    <div id="moveMenu" class="move-menu" style="display: none;">
        <div class="move-menu-header">Move Image to Bucket</div>
        <button onclick="reclassifyImage('male')">🔵 Male Only</button>
        <button onclick="reclassifyImage('female')">🔴 Female Only</button>
        <button onclick="reclassifyImage('both_male_and_female')">🟢 Both Genders</button>
        <button onclick="reclassifyImage('no_human_face')">⚫ No Human Face</button>
        <button onclick="reclassifyImage('uncertain')">🟠 Uncertain</button>
    </div>

    <div id="lightbox" class="lightbox" onclick="closeLightbox()">
        <img id="lightboxImg" src="" alt="Zoomed view" />
    </div>

    <div id="toast" class="toast">Successfully moved file</div>

    <script>
        let currentFilter = 'all';
        let activeImageFile = '';
        let activeImageFrom = '';
        let activeCardElement = null;

        // Filter functionality
        function filterCategory(cat) {{
            currentFilter = cat;
            const buttons = document.querySelectorAll('.tab-buttons .btn');
            buttons.forEach(btn => btn.classList.remove('active'));
            
            const activeButton = Array.from(buttons).find(btn => 
                btn.getAttribute('onclick').includes("'" + cat + "'")
            );
            if (activeButton) activeButton.classList.add('active');

            applyFiltersAndSearch();
        }}

        function handleSearch() {{
            applyFiltersAndSearch();
        }}

        function applyFiltersAndSearch() {{
            const searchValue = document.getElementById('searchInput').value.toLowerCase();
            const cards = document.querySelectorAll('.image-card');
            let visibleCount = 0;

            cards.forEach(card => {{
                const category = card.getAttribute('data-category');
                const filename = card.getAttribute('data-filename');
                
                const categoryMatch = (currentFilter === 'all' || category === currentFilter);
                const searchMatch = filename.includes(searchValue);

                if (categoryMatch && searchMatch) {{
                    card.style.display = 'flex';
                    visibleCount++;
                }} else {{
                    card.style.display = 'none';
                }}
            }});

            const noResults = document.getElementById('noResults');
            if (visibleCount === 0) {{
                noResults.style.display = 'block';
            }} else {{
                noResults.style.display = 'none';
            }}
        }}

        // Interactive verification reclassification actions
        function openMoveMenu(e, filename, fromCat) {{
            e.stopPropagation();
            activeImageFile = filename;
            activeImageFrom = fromCat;
            activeCardElement = e.target.closest('.image-card');
            
            const menu = document.getElementById('moveMenu');
            menu.style.display = 'flex';
            
            const rect = e.target.getBoundingClientRect();
            menu.style.top = (window.scrollY + rect.bottom + 5) + 'px';
            menu.style.left = (window.scrollX + rect.left) + 'px';
        }}

        // Close move menu on outside click
        document.addEventListener('click', () => {{
            document.getElementById('moveMenu').style.display = 'none';
        }});

        async function reclassifyImage(toCat) {{
            if (activeImageFrom === toCat) return;
            
            try {{
                const response = await fetch('/api/reclassify', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{
                        filename: activeImageFile,
                        from: activeImageFrom,
                        to: toCat
                    }})
                }});
                
                const result = await response.json();
                if (result.status === 'success') {{
                    activeCardElement.setAttribute('data-category', toCat);
                    
                    const badge = activeCardElement.querySelector('.category-badge');
                    const badgeClasses = ['badge-male', 'badge-female', 'badge-both', 'badge-noface', 'badge-uncertain'];
                    badgeClasses.forEach(c => badge.classList.remove(c));
                    
                    const classMap = {{
                        'male': 'badge-male',
                        'female': 'badge-female',
                        'both_male_and_female': 'badge-both',
                        'no_human_face': 'badge-noface',
                        'uncertain': 'badge-uncertain'
                    }};
                    badge.classList.add(classMap[toCat]);
                    
                    const nameMap = {{
                        'male': 'Male Only',
                        'female': 'Female Only',
                        'both_male_and_female': 'Both Genders',
                        'no_human_face': 'No Face',
                        'uncertain': 'Uncertain'
                    }};
                    badge.textContent = nameMap[toCat];
                    
                    // Update image src using relative location
                    const img = activeCardElement.querySelector('img');
                    img.src = result.new_path;
                    
                    // Update action button click binding
                    const actionBtn = activeCardElement.querySelector('.action-btn');
                    actionBtn.setAttribute('onclick', `openMoveMenu(event, '${{activeImageFile}}', '${{toCat}}')`);
                    
                    updateCounters(activeImageFrom, toCat);
                    
                    activeImageFrom = toCat;
                    applyFiltersAndSearch();
                    
                    showToast(`Reclassified: ${{activeImageFile}} moved to ${{nameMap[toCat]}}`);
                }} else {{
                    alert('Reclassification failed: ' + result.message);
                }}
            }} catch (e) {{
                console.error(e);
                alert('Could not contact live reclassification server. Ensure separate_faces.py is running with --serve.');
            }}
        }}

        function updateCounters(from, to) {{
            const classMap = {{
                'male': '.stat-male h2',
                'female': '.stat-female h2',
                'both_male_and_female': '.stat-both h2',
                'no_human_face': '.stat-noface h2',
                'uncertain': '.stat-uncertain h2'
            }};
            
            const fromElem = document.querySelector(classMap[from]);
            const toElem = document.querySelector(classMap[to]);
            
            if (fromElem) fromElem.textContent = parseInt(fromElem.textContent) - 1;
            if (toElem) toElem.textContent = parseInt(toElem.textContent) + 1;
        }}

        function showToast(msg) {{
            const toast = document.getElementById('toast');
            toast.textContent = msg;
            toast.classList.add('show');
            setTimeout(() => {{
                toast.classList.remove('show');
            }}, 3000);
        }}

        // Lightbox Zoom logic
        const cards = document.querySelectorAll('.image-card img');
        cards.forEach(img => {{
            img.style.cursor = 'zoom-in';
            img.addEventListener('click', (e) => {{
                e.stopPropagation();
                openLightbox(img.src);
            }});
        }});

        function openLightbox(src) {{
            const lightbox = document.getElementById('lightbox');
            const lightboxImg = document.getElementById('lightboxImg');
            lightboxImg.src = src;
            lightbox.style.display = 'flex';
        }}

        function closeLightbox() {{
            document.getElementById('lightbox').style.display = 'none';
        }}
        
        // Close on ESC
        document.addEventListener('keydown', (e) => {{
            if (e.key === 'Escape') closeLightbox();
        }});
    </script>
</body>
</html>
"""
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

def reconstruct_and_save_report(output_path: Path):
    """Reconstruct files_records and stats by scanning sorted subfolders, then overwrite summary_report.html on disk."""
    categories = ['male', 'female', 'both_male_and_female', 'no_human_face', 'uncertain']
    stats = {'total': 0, 'male': 0, 'female': 0, 'both': 0, 'no_face': 0, 'uncertain': 0}
    files_records = []
    
    for cat in categories:
        cat_dir = output_path / cat
        if cat_dir.exists() and cat_dir.is_dir():
            for f in cat_dir.iterdir():
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
                    stats['total'] += 1
                    if cat == 'male': stats['male'] += 1
                    elif cat == 'female': stats['female'] += 1
                    elif cat == 'both_male_and_female': stats['both'] += 1
                    elif cat == 'no_human_face': stats['no_face'] += 1
                    elif cat == 'uncertain': stats['uncertain'] += 1
                    
                    if cat == 'male':
                        details = "Detected 1 male face(s)."
                        faces_found = 1
                    elif cat == 'female':
                        details = "Detected 1 female face(s)."
                        faces_found = 1
                    elif cat == 'both_male_and_female':
                        details = "Detected male and female faces."
                        faces_found = 2
                    elif cat == 'uncertain':
                        details = "Borderline face detected; gender classification uncertain."
                        faces_found = 1
                    else:
                        details = "No human faces passed the size or confidence threshold."
                        faces_found = 0
                        
                    files_records.append({
                        'filename': f.name,
                        'rel_path': f"{cat}/{f.name}",
                        'category': cat,
                        'detector': "Live Updated",
                        'faces_found': faces_found,
                        'details': details
                    })
                    
    report_path = output_path / "summary_report.html"
    generate_html_report(report_path, stats, files_records)

def make_handler(output_path: Path):
    """Factory that creates an HTTP request handler configured to serve the output path and handle live reclassifications."""
    from http.server import SimpleHTTPRequestHandler
    import urllib.parse
    
    class LiveCorrectionHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            
        def translate_path(self, path):
            # Resolve requested url paths directly within the target output directory
            parsed = urllib.parse.urlparse(path)
            clean_path = parsed.path.strip('/')
            return str(output_path / clean_path)
            
        def do_POST(self):
            if self.path == '/api/reclassify':
                content_length = int(self.headers['Content-Length'])
                post_data = self.rfile.read(content_length)
                try:
                    data = json.loads(post_data.decode('utf-8'))
                    filename = data.get('filename')
                    from_cat = data.get('from')
                    to_cat = data.get('to')
                    
                    # Security Validation: Prevent Directory Traversal Attacks
                    allowed_cats = {'male', 'female', 'both_male_and_female', 'no_human_face', 'uncertain'}
                    if from_cat not in allowed_cats or to_cat not in allowed_cats:
                        raise ValueError("Access Denied: Invalid Category Name")
                        
                    src = output_path / from_cat / filename
                    dst_dir = output_path / to_cat
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    dst = dst_dir / filename
                    
                    if not is_safe_path(output_path, src) or not is_safe_path(output_path, dst):
                        raise PermissionError("Access Denied: Path Traversal Attempt Detected")
                    
                    # Prevent false collision triggers when moving to the same category
                    if src.resolve() == dst.resolve():
                        self.send_response(200)
                        self.send_header('Content-Type', 'application/json')
                        self.send_header('Access-Control-Allow-Origin', '*')
                        self.end_headers()
                        self.wfile.write(json.dumps({
                            'status': 'success', 
                            'new_path': f"{to_cat}/{filename}"
                        }).encode('utf-8'))
                        return
                    
                    # Handle name collisions gracefully
                    if dst.exists():
                        stem = dst.stem
                        suffix = dst.suffix
                        i = 1
                        while True:
                            candidate = dst_dir / f"{stem}__{i}{suffix}"
                            if not candidate.exists():
                                dst = candidate
                                break
                            i += 1
                            
                    robust_move(src, dst)
                    print(f"[Live Server] Reclassified: {filename} ({from_cat} -> {to_cat})")
                    
                    # Dynamically update the summary report on disk
                    reconstruct_and_save_report(output_path)
                    
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Access-Control-Allow-Origin', '*')
                    self.end_headers()
                    self.wfile.write(json.dumps({
                        'status': 'success', 
                        'new_path': f"{to_cat}/{dst.name}"
                    }).encode('utf-8'))
                except Exception as e:
                    self.send_response(500)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({'status': 'error', 'message': str(e)}).encode('utf-8'))
            else:
                self.send_response(404)
                self.end_headers()
                
    return LiveCorrectionHandler

def main():
    parser = argparse.ArgumentParser(description="High-Accuracy Gender-Based Face Separation Utility")
    parser.add_argument("--input", required=True, help="Path to the directory containing images to sort")
    parser.add_argument("--output", help="Optional path to output sorted folder. Defaults to creating subfolders in --input")
    parser.add_argument("--mode", choices=["copy", "move"], default="copy", help="File organization method (copy or move)")
    parser.add_argument("--confidence", type=float, default=0.80, help="Minimum face confidence score (0.0 to 1.0)")
    parser.add_argument("--gender-threshold", type=float, default=65.0, help="Confidence threshold for positive gender labeling (e.g., 65.0%%)")
    parser.add_argument("--min-face-size", type=int, default=80, help="Ignore face bounding boxes smaller than this height/width in pixels")
    parser.add_argument("--flip-check", action="store_true", help="Perform horizontal flipping and check for double consistency")
    parser.add_argument("--no-fallback", action="store_true", help="Disable MTCNN fallback detector (strictly RetinaFace only)")
    parser.add_argument("--strict", action="store_true", help="Mark uncertain faces as ignored instead of assigning to highest probability")
    parser.add_argument("--serve", action="store_true", help="Start the interactive live verification and manual override server")
    parser.add_argument("--port", type=int, default=8000, help="Port to host the live verification server on")
    
    args = parser.parse_args()
    
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists() or not input_path.is_dir():
        print(f"Error: Input directory not found at: {input_path}")
        sys.exit(1)
        
    output_path = Path(args.output).expanduser().resolve() if args.output else input_path
    
    # Establish targets
    categories = ['male', 'female', 'both_male_and_female', 'no_human_face', 'uncertain']
    for cat in categories:
        (output_path / cat).mkdir(parents=True, exist_ok=True)
        
    print("=" * 60)
    print(f"    GENDER SEPARATION RUN")
    print(f"    Input:               {input_path}")
    print(f"    Output:              {output_path}")
    print(f"    Mode:                {args.mode.upper()}")
    print(f"    Confidence:          {args.confidence}")
    print(f"    Gender Threshold:    {args.gender_threshold}%")
    print(f"    Strict Mode:         {args.strict}")
    print(f"    Horizontal Flip:     {args.flip_check}")
    print("=" * 60)
    
    # Gather image files
    all_files = list(input_path.iterdir())
    image_files = []
    for f in all_files:
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
            # Prevent re-processing already classified files if input == output
            if f.parent.name not in categories:
                image_files.append(f)
                
    image_files.sort()
    total_images = len(image_files)
    print(f"Found {total_images} image(s) to process.")
    if total_images == 0 and not args.serve:
        print("Nothing to process! Exiting.")
        sys.exit(0)
        
    stats = {'total': 0, 'male': 0, 'female': 0, 'both': 0, 'no_face': 0, 'uncertain': 0}
    files_records = []
    
    # State for visual similarity caching
    prev_img = None
    prev_males, prev_females, prev_ignored, prev_uncertain = 0, 0, 0, 0
    prev_detector_used = "RetinaFace"
    prev_results = []
    
    start_time = time.time()
    
    if total_images > 0:
        for idx, fpath in enumerate(image_files, start=1):
            print(f"\n[{idx}/{total_images}] Analyzing '{fpath.name}'...")
            img = load_image(fpath)
            if img is None:
                print(" -> [Skip] Failed to load image array.")
                continue
                
            detector_used = "RetinaFace"
            results = []
            
            # Fast frame-similarity check to speed up video processing
            is_similar = False
            if prev_img is not None and prev_img.shape == img.shape:
                try:
                    gray_curr = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    gray_prev = cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY)
                    gray_curr_small = cv2.resize(gray_curr, (160, 120))
                    gray_prev_small = cv2.resize(gray_prev, (160, 120))
                    diff = cv2.absdiff(gray_curr_small, gray_prev_small)
                    mad = np.mean(diff)
                    if mad < 5.0:
                        is_similar = True
                        print(f" -> [Similarity Cache] Visually identical to previous frame (MAD = {mad:.3f}). Reusing classification.")
                except Exception as e:
                    pass
            
            if is_similar:
                males, females, ignored, uncertain = prev_males, prev_females, prev_ignored, prev_uncertain
                detector_used = prev_detector_used
                results = prev_results
            else:
                # 1. Primary Analysis: RetinaFace
                results, angle_used = analyze_image_faces(img, fpath, 'retinaface')
                if angle_used > 0:
                    detector_used = f"RetinaFace (Rotated {angle_used}°)"
                
                # 2. Secondary Analysis: MTCNN (Fallback if RetinaFace found no faces and fallback isn't disabled)
                if len(results) == 0 and not args.no_fallback:
                    print(" -> RetinaFace found no faces. Attempting MTCNN fallback...")
                    results, angle_used = analyze_image_faces(img, fpath, 'mtcnn')
                    if angle_used > 0:
                        detector_used = f"MTCNN (Rotated {angle_used}°)"
                    else:
                        detector_used = "MTCNN" if len(results) > 0 else "RetinaFace"
                    
                males, females, ignored, uncertain = classify_gender_composition(
                    results, 
                    args.min_face_size, 
                    args.confidence, 
                    args.gender_threshold, 
                    args.strict
                )
                
                # 3. Optional Flip-check Consistency
                if args.flip_check and (males > 0 or females > 0 or uncertain > 0):
                    # Run same checks on flipped image to verify accuracy
                    flipped_img = cv2.flip(img, 1)
                    f_results, f_angle = analyze_image_faces(flipped_img, fpath, 'retinaface')
                    if len(f_results) == 0 and not args.no_fallback:
                        f_results, f_angle = analyze_image_faces(flipped_img, fpath, 'mtcnn')
                        
                    fm, ff, _, fu = classify_gender_composition(
                        f_results, 
                        args.min_face_size, 
                        args.confidence, 
                        args.gender_threshold, 
                        args.strict
                    )
                    
                    # If mismatch, report as warning or drop to uncertain / no human face in strict
                    if fm != males or ff != females or fu != uncertain:
                        print(f" -> [Consistency Warning] Original (M:{males}, F:{females}, U:{uncertain}) != Flipped (M:{fm}, F:{ff}, U:{fu})")
                        if args.strict:
                            # In strict mode, mismatch drops the image to a lower confidence bucket
                            males, females, uncertain = 0, 0, 0
                        else:
                            # Average or rely on the primary pass
                            pass
                        
            # Decide category
            if uncertain > 0:
                category = 'uncertain'
                stats['uncertain'] += 1
                details = f"Detected {uncertain} borderline face(s) (uncertain classification)."
            elif males > 0 and females > 0:
                category = 'both_male_and_female'
                stats['both'] += 1
                details = f"Detected {males} male(s) and {females} female(s)."
            elif males > 0 and females == 0:
                category = 'male'
                stats['male'] += 1
                details = f"Detected {males} male face(s)."
            elif females > 0 and males == 0:
                category = 'female'
                stats['female'] += 1
                details = f"Detected {females} female face(s)."
            else:
                category = 'no_human_face'
                stats['no_face'] += 1
                details = "No human faces passed the size or confidence threshold."
                detector_used = "N/A"
                
            stats['total'] += 1
            print(f" -> Classification: {category.upper()} ({details})")
            
            # Determine unique destination path to avoid collisions
            dest_dir = output_path / category
            dest_file = dest_dir / fpath.name
            
            if dest_file.exists():
                stem = fpath.stem
                suffix = fpath.suffix
                i = 1
                while True:
                    candidate = dest_dir / f"{stem}__{i}{suffix}"
                    if not candidate.exists():
                        dest_file = candidate
                        break
                    i += 1
                    
            # Move or Copy file
            try:
                if args.mode == "move":
                    robust_move(fpath, dest_file)
                else:
                    shutil.copy2(str(fpath), str(dest_file))
            except Exception as e:
                print(f" -> [Error] Failed to file-manage image: {e}")
                continue
                
            # Log record for the HTML report
            # We want the relative path from the output folder for the HTML display
            rel_path = f"{category}/{dest_file.name}"
            files_records.append({
                'filename': dest_file.name,
                'rel_path': rel_path,
                'category': category,
                'detector': detector_used,
                'faces_found': males + females + uncertain,
                'details': details
            })
            
            # Save state for visual similarity cache
            prev_img = img
            prev_males = males
            prev_females = females
            prev_ignored = ignored
            prev_uncertain = uncertain
            prev_detector_used = detector_used
            prev_results = results
            
        # Generate HTML Gallery report
        report_path = output_path / "summary_report.html"
        print(f"\nGenerating visual verification gallery...")
        generate_html_report(report_path, stats, files_records)
        print(f"Gallery written successfully to: {report_path}")
        
        elapsed = time.time() - start_time
        print("=" * 60)
        print("    RUN SUMMARY")
        print(f"    Total Processed:     {stats['total']}")
        print(f"    Male Only:           {stats['male']}")
        print(f"    Female Only:         {stats['female']}")
        print(f"    Both Genders:        {stats['both']}")
        print(f"    No Face:             {stats['no_face']}")
        print(f"    Uncertain:           {stats['uncertain']}")
        print(f"    Time Elapsed:        {elapsed:.2f}s ({elapsed/max(1, stats['total']):.2f}s/img)")
        print("=" * 60)
        
    # Start Interactive Live Server if requested
    if args.serve:
        import socketserver
        handler_class = make_handler(output_path)
        socketserver.TCPServer.allow_reuse_address = True
        
        # If we didn't run processing (just starting server), try to reconstruct stats/records from folders!
        if total_images == 0:
            print("\nReconstructing gallery from existing sorted directories...")
            for cat in categories:
                cat_dir = output_path / cat
                if cat_dir.exists() and cat_dir.is_dir():
                    for f in cat_dir.iterdir():
                        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
                            stats['total'] += 1
                            if cat == 'male': stats['male'] += 1
                            elif cat == 'female': stats['female'] += 1
                            elif cat == 'both_male_and_female': stats['both'] += 1
                            elif cat == 'no_human_face': stats['no_face'] += 1
                            elif cat == 'uncertain': stats['uncertain'] += 1
                            
                            files_records.append({
                                'filename': f.name,
                                'rel_path': f"{cat}/{f.name}",
                                'category': cat,
                                'detector': "Loaded from cache",
                                'faces_found': 1 if cat in ['male', 'female', 'uncertain'] else (2 if cat == 'both_male_and_female' else 0),
                                'details': f"Pre-sorted in {cat}."
                            })
            # Re-generate HTML
            report_path = output_path / "summary_report.html"
            generate_html_report(report_path, stats, files_records)
            
        print("\n" + "=" * 60)
        print("    LIVE VERIFICATION DASHBOARD IS ONLINE")
        print("=" * 60)
        print(f"    URL:                 http://localhost:{args.port}/summary_report.html")
        print(f"    Verification Folder: {output_path}")
        print("    Click 'Move Category' on any image card to correct it instantly.")
        print("    Press Ctrl+C to close the server at any time.")
        print("=" * 60)
        
        import webbrowser
        try:
            print(" -> Automatically opening the dashboard in your default browser...")
            webbrowser.open(f"http://localhost:{args.port}/summary_report.html")
        except Exception as e:
            print(f" -> Could not auto-open browser: {e}")
        
        with socketserver.TCPServer(("", args.port), handler_class) as httpd:
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                print("\nLive server stopped. All changes saved permanently on disk!")

if __name__ == "__main__":
    main()
