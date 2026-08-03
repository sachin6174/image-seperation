import cv2
from deepface import DeepFace
from pathlib import Path

def bootstrap_reference(video_path: Path, output_ref_path: Path):
    print("Opening video to auto-extract reference face...")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("Error: Cannot open video.")
        return False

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
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(80, 80))
            
            if len(faces) > 0:
                h_img, w_img = frame.shape[:2]
                for (x, y, w, h) in faces:
                    # Crop face region
                    x1 = max(0, x - int(w * 0.15))
                    y1 = max(0, y - int(h * 0.15))
                    x2 = min(w_img, x + w + int(w * 0.15))
                    y2 = min(h_img, y + h + int(h * 0.15))
                    
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                        
                    try:
                        # Classify gender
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
                            print(f"Success: Found female face at {current_time:.2f}s with {woman_prob:.1f}% confidence.")
                            cv2.imwrite(str(output_ref_path), crop)
                            print(f"Saved reference face to: {output_ref_path}")
                            found = True
                            break
                    except Exception as e:
                        pass
                if found:
                    break
        frame_idx += 1
        
    cap.release()
    return found

video_file = Path("Mere_Mehboob_Tujhe_Meri_Muhabbat_Ki_Kasam_-_Lata_Mangeshkar_Version_Sadhana_Songs_Mere_Mehboob.mp4")
ref_file = Path("sadhana_ref.jpg")
bootstrap_reference(video_file, ref_file)
