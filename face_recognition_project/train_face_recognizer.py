import os
import cv2
import numpy as np

# Directory holding the training data
# Expecting dataset/<person_name>/<image-files>
DATASET_DIR = "dataset"
OUTPUT_DIR = "output"
MODEL_PATH = os.path.join(OUTPUT_DIR, "face_trainer.yml")

# Choose LBPH face recognizer (works well for small datasets)
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Load Haar Cascade from OpenCV data (standard install path)
casc_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(casc_path)

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

face_samples = []
face_ids = []
label_map = {}

print("[INFO] Starting training data preparation...")

current_id = 0
for root, dirs, files in os.walk(DATASET_DIR):
    for dir_name in sorted(dirs):
        person_dir = os.path.join(root, dir_name)
        label = dir_name
        if label not in label_map:
            label_map[label] = current_id
            current_id += 1
        person_id = label_map[label]

        for image_name in os.listdir(person_dir):
            image_path = os.path.join(person_dir, image_name)
            if not image_path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue
            img = cv2.imread(image_path)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(50, 50))

            for (x, y, w, h) in faces:
                face_samples.append(gray[y:y+h, x:x+w])
                face_ids.append(person_id)

print(f"[INFO] {len(face_samples)} face samples collected for {len(label_map)} identities.")

if len(face_samples) == 0:
    raise RuntimeError("No face samples found. Ensure dataset is in dataset/<person_name>/images.")

print("[INFO] Training recognizer...")
recognizer.train(face_samples, np.array(face_ids))
recognizer.write(MODEL_PATH)

# Save label mapping
label_map_path = os.path.join(OUTPUT_DIR, "labels.txt")
with open(label_map_path, "w") as f:
    for name, idx in label_map.items():
        f.write(f"{idx},{name}\n")

print(f"[INFO] Training complete. Model saved at: {MODEL_PATH}")
print(f"[INFO] Label map saved at: {label_map_path}")
