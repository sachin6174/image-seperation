import cv2
import numpy as np

def get_first_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if ret:
        return frame
    return None

frame_a = get_first_frame("test_A.mp4")
frame_b = get_first_frame("test_B.mp4")

if frame_a is not None and frame_b is not None:
    # Check if they are identical
    diff = cv2.absdiff(frame_a, frame_b)
    non_zero = np.count_nonzero(diff)
    print(f"First frame difference: {non_zero} non-zero pixels out of {diff.size}")
    if non_zero > 0:
        print("Warning: The first frames are different! This means the scenes started at different points.")
        # Let's check which timestamp they correspond to in the original video
        # We can write out the images to verify visually
        cv2.imwrite("first_frame_A.jpg", frame_a)
        cv2.imwrite("first_frame_B.jpg", frame_b)
        print("Saved first_frame_A.jpg and first_frame_B.jpg")
    else:
        print("The first frames are identical.")
else:
    print("Error reading frames.")
