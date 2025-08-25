"""
Smart Face Recognition System
================================

This module implements a complete self‑learning face recognition system using
OpenCV’s LBPH (Local Binary Patterns Histograms) algorithm. It can detect
faces from a webcam feed, recognise previously registered users and prompt
for registration when an unknown face appears. New users are automatically
added to the training set and the model is retrained on the fly. Optionally
attendance can be logged to a CSV file.

Directory structure
-------------------
The program assumes the following folder layout (see the guide for details):

```
smart_face_recognition_project/
    dataset/               # Stores face images
    labels.json            # ID -> name mapping
    trainer.yml            # Trained LBPH model
    smart_recognize.py     # Main script for detection, registration, recognition
    attendance.csv         # Optional: logs recognised users with timestamp
```

Before running the script make sure the required packages are installed
(`opencv‑contrib‑python` and `numpy`) and that a webcam is available. To
install dependencies run:

    pip install opencv‑contrib‑python numpy

Note: it is important to use the *opencv‑contrib‑python* package rather than
opencv‑python to ensure the LBPH recogniser is available【428151445119878†screenshot】.

Usage
-----

Run this script from a terminal:

```
python smart_face_recognition_project_full_code.py
```

During execution the program will open a window showing the camera feed. If
an unknown face is detected a message prompts the operator to press ‘n’ to
register the new user. Names are typed into the terminal and 30 images are
captured automatically to create a robust face model【450509874859337†screenshot】.  After capture the
recogniser retrains and subsequent sightings of that user will be
recognised automatically. Press ‘q’ at any time to quit.【744516753181233†screenshot】

This script demonstrates how to combine OpenCV’s face detection with
LBPH‑based recognition and incremental training. It is intentionally
self‑contained and suitable for small experiments, personal projects or
attendance systems.
"""

import cv2
import os
import json
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple


class FaceRecognitionSystem:
    """Encapsulates face detection, recognition, registration and training."""

    def __init__(
        self,
        dataset_folder: str = "dataset",
        labels_file: str = "labels.json",
        trainer_file: str = "trainer.yml",
        attendance_file: str = "attendance.csv",
        target_images: int = 30,
        confidence_threshold: float = 70.0,
    ) -> None:
        # Create dataset directory if it doesn’t exist
        os.makedirs(dataset_folder, exist_ok=True)
        self.dataset_folder = dataset_folder
        self.labels_file = labels_file
        self.trainer_file = trainer_file
        self.attendance_file = attendance_file
        self.target_images = target_images
        self.confidence_threshold = confidence_threshold
        # Load or initialise labels
        self.labels: Dict[str, str] = {}
        if os.path.exists(labels_file):
            try:
                with open(labels_file, "r", encoding="utf-8") as f:
                    self.labels = json.load(f)
            except (json.JSONDecodeError, IOError):
                # Fall back to empty mapping if file is corrupt
                self.labels = {}
        # Load recogniser
        # Note: LBPHFaceRecognizer_create is part of opencv-contrib-python
        self.recogniser = cv2.face.LBPHFaceRecognizer_create()
        # If a trained model exists, load it
        if os.path.exists(trainer_file):
            try:
                self.recogniser.read(trainer_file)
            except cv2.error:
                # If the model cannot be read, ignore and retrain later
                pass
        # Initialise face detector with Haar cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def _save_labels(self) -> None:
        """Persist the labels dictionary to disk as JSON."""
        with open(self.labels_file, "w", encoding="utf-8") as f:
            json.dump(self.labels, f, indent=4)

    def _collect_dataset(self, user_id: str, user_name: str) -> None:
        """
        Capture a fixed number of face images from the webcam for a new user.

        The function displays the live feed and automatically saves the face
        regions into the dataset folder. It uses the same cascade classifier
        for detection as the recognition loop. Capturing multiple samples with
        slight variations in pose and lighting improves the robustness of the
        trained model.
        """
        cap = cv2.VideoCapture(0)
        count = 0
        print(f"[INFO] Collecting {self.target_images} images for {user_name}…")
        while count < self.target_images:
            ret, frame = cap.read()
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            # Save each detected face
            for (x, y, w, h) in faces:
                face_img = gray[y : y + h, x : x + w]
                count += 1
                img_path = os.path.join(
                    self.dataset_folder, f"User.{user_id}.{count}.jpg"
                )
                cv2.imwrite(img_path, face_img)
                # Draw a rectangle to show progress
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.putText(
                    frame,
                    f"Capturing {count}/{self.target_images}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2,
                )
                break  # only save the first face per frame
            cv2.imshow("Registering", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyWindow("Registering")
        print(f"[INFO] Completed dataset collection for {user_name}.")

    def _prepare_training_data(self) -> Tuple[List[np.ndarray], List[int]]:
        """
        Read all images from the dataset folder and return lists of face images and
        corresponding numeric labels. The filename convention is expected to be
        User.<id>.<count>.jpg. Unknown files are ignored.
        """
        face_samples: List[np.ndarray] = []
        face_ids: List[int] = []
        for fname in os.listdir(self.dataset_folder):
            if not fname.lower().startswith("user."):
                continue
            parts = fname.split(".")
            if len(parts) < 3:
                continue
            _, id_str, _ = parts[0:3]
            try:
                label_id = int(id_str)
            except ValueError:
                continue
            path = os.path.join(self.dataset_folder, fname)
            # Read image in grayscale
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            face_samples.append(img)
            face_ids.append(label_id)
        return face_samples, face_ids

    def train_recogniser(self) -> None:
        """
        Train (or retrain) the LBPH face recogniser using images in the dataset.
        The trained model is saved to disk. If no training data is available
        nothing happens.
        """
        print("[INFO] Training recogniser…")
        faces, ids = self._prepare_training_data()
        if not faces:
            print("[WARN] No training images found. Skipping training.")
            return
        self.recogniser = cv2.face.LBPHFaceRecognizer_create()
        self.recogniser.train(faces, np.array(ids))
        self.recogniser.save(self.trainer_file)
        print(
            f"[INFO] Training complete. Model saved to '{self.trainer_file}'."
        )

    def _log_attendance(self, user_id: str, name: str) -> None:
        """
        Append an attendance record for the recognised user to the CSV file.

        Each row contains timestamp, user ID and name. Duplicate entries are not
        filtered – modify as needed if only one entry per user per session is
        desired.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        new_line = f"{timestamp},{user_id},{name}\n"
        # Append to CSV
        with open(self.attendance_file, "a", encoding="utf-8") as f:
            f.write(new_line)

    def recognise_from_camera(self) -> None:
        """
        Start the webcam loop for detection and recognition.

        Faces are detected using a Haar cascade. If the model has been trained
        (trainer file exists) each face is passed through the recogniser. When
        confidence is below the threshold the name is displayed. Otherwise the
        system invites the operator to register the new user.
        """
        cap = cv2.VideoCapture(0)
        print("[INFO] Starting camera. Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            for (x, y, w, h) in faces:
                roi = gray[y : y + h, x : x + w]
                user_id = None
                conf = 1000.0  # default high confidence (low match)
                # Predict only if model exists and has been trained
                if os.path.exists(self.trainer_file) and len(self.labels) > 0:
                    try:
                        user_id_pred, conf_pred = self.recogniser.predict(roi)
                        user_id = user_id_pred
                        conf = conf_pred
                    except cv2.error:
                        pass
                if user_id is not None and conf < self.confidence_threshold:
                    # Recognised face
                    name = self.labels.get(str(user_id), f"User {user_id}")
                    cv2.putText(
                        frame,
                        f"Welcome back, {name}",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )
                    # Optionally log attendance
                    self._log_attendance(str(user_id), name)
                else:
                    # Unknown face
                    cv2.putText(
                        frame,
                        "New user: press 'n' to register",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                # Draw bounding box on the face
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)
            cv2.imshow("Face Recognition", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                # Exit the loop
                break
            if key == ord("n"):
                # Register a new user
                cap.release()
                cv2.destroyWindow("Face Recognition")
                # Determine next available numeric ID
                next_id = (max([int(k) for k in self.labels.keys()] + [0]) + 1)
                name = input("Enter the new user's name: ").strip()
                if not name:
                    print("[WARN] Name cannot be empty. Registration cancelled.")
                else:
                    self.labels[str(next_id)] = name
                    self._save_labels()
                    # Collect dataset and retrain
                    self._collect_dataset(str(next_id), name)
                    self.train_recogniser()
                # Restart camera
                cap = cv2.VideoCapture(0)
                print(
                    "[INFO] Returning to recognition mode. Press 'q' to quit or 'n' to register another user."
                )
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    system = FaceRecognitionSystem()
    # Perform an initial training if a dataset exists but no model file
    if not os.path.exists(system.trainer_file):
        system.train_recogniser()
    # Start real‑time recognition
    system.recognise_from_camera()


if __name__ == "__main__":
    main()