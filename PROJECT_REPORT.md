# Face Recognition Project Report

## 1. Problem Definition

The goal is to build an end-to-end face recognition system using computer vision techniques. The system should identify people in live webcam footage by matching detected faces against a trained gallery. This task is important because face recognition is widely used in access control, attendance systems, and human-computer interaction.

## 2. Why it Matters

- Real-time personal authentication and security verification
- Non-contact user identification, especially relevant for public health contexts
- Many practical applications in robotics, retail analytics, and smart homes

## 3. Approach and System Design

### 3.1. Dataset Organization

- Folder pattern: `dataset/<person_name>/image1.jpg`
- Expect at least 5-10 images per person to improve robustness
- Images must contain the frontal face with varying orientations and lighting

### 3.2. Face Detection

- Used OpenCV Haar cascade `haarcascade_frontalface_default.xml`
- Convert frames to grayscale for faster processing
- Detect bounding boxes with `detectMultiScale` (scaleFactor=1.2, minNeighbors=5)

### 3.3. Face Recognition

- Used LBPH (Local Binary Patterns Histogram) recognizer from OpenCV (`cv2.face.LBPHFaceRecognizer_create`)
- LBPH works well on less data and is robust to lighting shifts
- Training on detected face patches and mapping string labels to integer IDs

### 3.4. Recognition Pipeline

- Capture video from primary camera
- Detect faces in each frame
- Predict identity with model and display recognized name + confidence
- Use a threshold (70 by default) to label unknown persons when confidence is low

## 4. Key Decisions

- Chose LBPH instead of Eigenfaces/Fisherfaces for lower sample size requirement and real-time performance.
- Kept data pipeline simple for replicability: directory-based dataset plus flat label map file.
- Separated training and recognition steps for offline model creation and fast run-time inference.

## 5. Challenges Faced

- Face detection sensitivity: Haar cascades can miss faces at extreme angle or low light.
- Label mapping and class IDs needed careful handling to avoid mismatch.
- `cv2.face` module requires OpenCV contrib package; users may install wrong package.
- Confidence threshold: tuning needed to reduce false matches and avoid excessive false unknowns.

## 6. What I Learned

- The importance of dataset quality and subject pose coverage for accurate face recognition.
- The OpenCV `face` module workflow (training, saving, loading model) is simple and effective for small projects.
- Balancing detection recall vs. precision is vital for live recognition systems.
- The documentation and runbook are as crucial as code for handoff / reproducibility.

## 7. Future Work

- Add data augmentation (rotation, brightness) to improve robustness.
- Replace Haar cascade with a DNN-based detector (e.g., `cv2.dnn` with Caffe/TensorFlow model).
- Expand to SVM/face embedding methods (FaceNet, ArcFace) for higher accuracy in large galleries.
- Implement logging and evaluation metrics (accuracy, confusion matrix, FPS). 
