# Driver Drowsiness Detection

## Overview
This project monitors a driver's face in real-time using a webcam and detects drowsiness.  
If the system detects that the driver’s eyes are closed for too long or if yawning occurs,  
it triggers an alarm to warn the driver. This helps prevent accidents caused by drowsiness.

## How It Works
1. The system uses OpenCV to detect the face and eyes.
2. dlib's facial landmark predictor identifies eye and mouth positions.
3. If eyes remain closed or a yawn is detected beyond a threshold, an alarm sounds.
4. Works in real-time, giving immediate feedback to the driver.

## Project Files
- `drowsiness_detection.py` — Main Python script.
- `shape_predictor_68_face_landmarks.dat` — Pre-trained facial landmark model (required by dlib).
- `haarcascade_frontalface_default.xml` — Haar cascade for face detection.
- `haarcascade_eye.xml` — Haar cascade for eye detection.
- `alarm.wav` — Alarm sound that plays when drowsiness is detected.
- `requirements.txt` — Python dependencies.
- `venv/` — Virtual environment (optional).

## Setup Instructions

```bash
1. Make sure Python 3.x is installed.

2. Install dependencies:
pip install -r requirements.txt
 
3.Ensure all files (.py, .dat, .xml, .wav) are in the same project folder.

4. Run the script:
python drowsiness_detection.py

5.Your webcam will activate and start monitoring. Make sure you are well-lit.

Notes

- The shape_predictor_68_face_landmarks.dat file is essential; without it, dlib cannot detect eyes or facial landmarks.
- You can replace alarm.wav with any short WAV sound file.
- Ensure camera permissions are enabled.
- Keep the webcam focused on your face for accurate detection.


Made with ❤️ by Aurangzaib Malik
