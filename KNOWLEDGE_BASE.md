# High-Accuracy Face & Gender Separation Engine: Knowledge Base

Welcome to the knowledge base of the **Face & Gender Separation Engine**. This system is optimized to download streams, extract frames, detect human faces, classify genders, and dynamically generate an interactive web dashboard for easy visual verification on your local device.

---

## 🗺️ System Architecture Diagram

This flowchart traces the end-to-end processing pipeline from a YouTube link or input folder to the final sorted directories and visual report:

```mermaid
graph TD
    A[YouTube URL / input Folder] -->|yt-dlp w/ Mobile Client spoofing| B(youtube_extraction/downloaded_video.mp4)
    B -->|OpenCV Frame Extraction| C(youtube_extraction/extracted_frames/)
    C -->|Cascade Bounding Box Search| D{Face Found in Frame?}
    D -->|No| E[no_human_face/]
    
    D -->|Yes: Primary Detector RetinaFace| F[Expand ROI by 15%]
    D -->|Yes: Fallback Detector MTCNN| F
    
    F -->|DeepFace Gender Analysis| G{Gender Score Check}
    G -->|Man >= 65%| H[Male Faces]
    G -->|Woman >= 65%| I[Female Faces]
    G -->|< 65% & --strict| J[Ignored/Unsure]
    G -->|< 65% & Loose| K[Assigned to Max Prob]
    
    H --> L{Composition Decision}
    I --> L
    J --> L
    
    L -->|Only Male Faces| M[male/]
    L -->|Only Female Faces| N[female/]
    L -->|Both Male & Female| O[both_male_and_female/]
    L -->|No Faces Passed Filters| E
    
    M --> P((Generate summary_report.html))
    N --> P
    O --> P
    E --> P
```

---

## 🧠 Face Classifier Decision Tree

This diagram maps out the logic used by `separate_faces.py` to evaluate every image and assign it to its exact folder:

```mermaid
graph TD
    Start([Analyze Image]) --> Detector{Run RetinaFace / MTCNN}
    Detector -->|No faces found| NoFace[Bucket: no_human_face]
    
    Detector -->|Faces detected| Filter{Apply Face Filters}
    Filter -->|Width/Height < 80px or Conf < 0.8| IgnoreFace[Ignore face as background noise]
    Filter -->|Face passes quality thresholds| GenderCheck{Check Gender Scores}
    
    GenderCheck -->|Probability >= 65%| Assign[Assign Gender Label]
    GenderCheck -->|Probability < 65%| StrictCheck{Is --strict active?}
    StrictCheck -->|Yes| IgnoreLowConf[Ignore Face]
    StrictCheck -->|No| AssignMax[Assign to highest probability]
    
    Assign --> CompCheck{Evaluate overall face counts}
    AssignMax --> CompCheck
    
    CompCheck -->|Males > 0 AND Females == 0| MaleBucket[Bucket: male]
    CompCheck -->|Females > 0 AND Males == 0| FemaleBucket[Bucket: female]
    CompCheck -->|Males > 0 AND Females > 0| BothBucket[Bucket: both_male_and_female]
    CompCheck -->|All faces ignored or filtered| NoFace
```

---

## 📁 Active File Inventory

The codebase has been refactored and cleaned. Only the active, high-performance files have been preserved:

### 1. `separate_faces.py`
The core neural-network powered classifier. It performs:
* **Multi-Detector Cascade**: RetinaFace (extremely precise, deep-learning based) coupled with an automatic fallback to MTCNN (in case a face was missed).
* **Smart Expansion**: Expands bounding boxes by 15% to feed hair/clothing features into the classifier.
* **Double-Pass Consistency (`--flip-check`)**: Validates detections against horizontally flipped copies.
* **Dashboard Emitter**: Compiles an offline-ready HTML5 visual verification gallery.

### 2. `download_and_extract.py`
The streaming, extraction, and orchestrating script. It handles:
* **Spoofed Client Signatures**: Communicates using Android and iOS player client configs, completely bypassing YouTube's 403 Forbidden blocking.
* **Interval Sampling (`--frame-step`)**: Extracts only representative frames (e.g. 1 per second) to maximize performance and protect disk space.
* **Auto-Triggering**: Links the downloader directly to the classifier, providing a single-click pipeline from URL to sorted folders.

---

## 📈 CLI Cheat Sheet

### Run the full download pipeline:
```bash
python3 download_and_extract.py --url "YOUTUBE_URL" --frame-step 30
```

### Process a local folder directly:
```bash
python3 separate_faces.py --input "/path/to/photos" --mode copy
```

### Run an ultra-strict verification on a folder:
```bash
python3 separate_faces.py --input "/path/to/photos" --strict --flip-check
```

---

## 🖥️ Interactive Verification Dashboard

The generated `summary_report.html` is fully interactive and runs 100% locally in any browser:
* **Overview Metrics**: Instantly shows how many images landed in each of the 4 buckets.
* **Filtering Tabs**: Switch between `All`, `Male Only`, `Female Only`, `Both`, and `No Face` instantly.
* **Fuzzy Search**: Filter image cards instantly as you type filenames in the search bar.
* **Lightbox Zoom**: Click on any card to view it at full scale without opening files.
