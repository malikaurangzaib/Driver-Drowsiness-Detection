import cv2
import dlib
import numpy as np
from scipy.spatial import distance
from playsound import playsound
from PIL import Image
import threading

# ----------------------------
# Functions
# ----------------------------
def eye_aspect_ratio(eye):
    """Calculate Eye Aspect Ratio (EAR)"""
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def sound_alarm(path):
    """Play alarm sound in a separate thread"""
    playsound(path)

# ----------------------------
# Constants
# ----------------------------
LEFT_EYE = list(range(36, 42))
RIGHT_EYE = list(range(42, 48))
EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 15

counter = 0
alarm_on = False

# ----------------------------
# Load models
# ----------------------------
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
detector = dlib.get_frontal_face_detector()

# ----------------------------
# Video capture
# ----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot access camera. Enable camera permissions.")
    exit()

# ----------------------------
# Main loop
# ----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    # ----------------------------
    # Convert OpenCV frame to PIL Image (macOS-safe)
    # ----------------------------
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)
    gray = pil_img.convert("L")  # grayscale
    gray = np.array(gray, dtype=np.uint8)
    gray = np.ascontiguousarray(gray)  # make contiguous for dlib

    # ----------------------------
    # Detect faces
    # ----------------------------
    faces = detector(gray, 0)

    for face in faces:
        shape = predictor(gray, face)
        shape = np.array([[p.x, p.y] for p in shape.parts()])

        left_eye = shape[LEFT_EYE]
        right_eye = shape[RIGHT_EYE]

        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2.0

        # Draw eyes
        for (x, y) in np.concatenate((left_eye, right_eye)):
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        # Check for drowsiness
        if ear < EAR_THRESHOLD:
            counter += 1
            if counter >= CONSEC_FRAMES:
                if not alarm_on:
                    alarm_on = True
                    threading.Thread(target=sound_alarm, args=("alarm.wav",), daemon=True).start()
                cv2.putText(frame, "DROWSINESS ALERT!", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        else:
            counter = 0
            alarm_on = False

    # Show the frame
    cv2.imshow("Driver Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
