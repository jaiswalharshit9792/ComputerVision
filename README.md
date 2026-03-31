# ComputerVision Face Recognition Project

This repository provides a complete OpenCV-based face recognition pipeline using LBPH.

## Project structure

- `face_recognition_project/train_face_recognizer.py` - trains the LBPH face recognizer from a dataset
- `face_recognition_project/recognize_faces.py` - runs live webcam recognition
- `face_recognition_project/requirements.txt` - Python dependencies
- `PROJECT_REPORT.md` - project report covering problem, approach, decisions, challenges, and learnings

## Setup

1. Create a Python virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r face_recognition_project/requirements.txt
   ```
3. Prepare data:
   - Create dataset folders: `face_recognition_project/dataset/<person_name>/*.jpg`
   - Ensure good lighting and multiple images per subject
4. Train model:
   ```bash
   python face_recognition_project/train_face_recognizer.py
   ```
5. Run recognition:
   ```bash
   python face_recognition_project/recognize_faces.py
   ```

## Notes

- If using a laptop webcam, ensure no other apps use the camera while running recognition.
- Adjust `minNeighbors` and `confidence` threshold in code for your data quality.
