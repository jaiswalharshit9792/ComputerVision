import cv2
import os

MODEL_PATH = os.path.join("face_recognition_project", "output", "face_trainer.yml")
LABELS_PATH = os.path.join("face_recognition_project", "output", "labels.txt")

recognizer = cv2.face.LBPHFaceRecognizer_create()
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Trainer model not found: {MODEL_PATH}. Run train_face_recognizer.py first.")
recognizer.read(MODEL_PATH)

# Load label mapping
labels = {}
with open(LABELS_PATH, "r") as f:
    for line in f:
        idx, name = line.strip().split(",")
        labels[int(idx)] = name

casc_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(casc_path)

print("[INFO] Starting camera for face recognition. Press 'q' to quit.")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Unable to open webcam for live recognition")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(50, 50))

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        id_, confidence = recognizer.predict(face)

        if confidence < 70:
            name = labels.get(id_, "Unknown")
            label = f"{name} ({confidence:.1f})"
        else:
            label = f"Unknown ({confidence:.1f})"

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
