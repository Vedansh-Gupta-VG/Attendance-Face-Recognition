import cv2
import os
import numpy as np
from PIL import Image
import pickle

print(" Starting LBPH model training...")

# --- Paths ---
DATASET_PATH = 'images_db' 
CASCADE_PATH = 'haarcascade_frontalface_default.xml'

# --- Load Haar Cascade ---
detector = cv2.CascadeClassifier(CASCADE_PATH)
if detector.empty():
    print(" Error: Haar Cascade XML not found!")
    exit()

# --- Initialize LBPH Recognizer ---
recognizer = cv2.face.LBPHFaceRecognizer_create()

# --- Function: Load and preprocess dataset ---
def get_images_and_labels(path):
    face_samples = []
    ids = []
    label_id = 0
    id_map = {}  # {label_id: person_name}

    print("\n Scanning dataset directory...")
    for person_name in sorted(os.listdir(path)):
        person_path = os.path.join(path, person_name)
        if not os.path.isdir(person_path):
            continue

        print(f" Processing: {person_name} (ID {label_id})")
        id_map[label_id] = person_name

        for image_name in os.listdir(person_path):
            image_path = os.path.join(person_path, image_name)
            try:
                # Load image in grayscale
                pil_image = Image.open(image_path).convert('L')
                img_numpy = np.array(pil_image, 'uint8')

                # Detect faces in the image
                faces = detector.detectMultiScale(img_numpy)

                # --- This is the correct pipeline ---
                for (x, y, w, h) in faces:
                    # 1. Crop the face
                    face_crop = img_numpy[y:y+h, x:x+w]
                    # 2. Equalize the *crop*
                    face_equalized = cv2.equalizeHist(face_crop)
                    # 3. Resize the equalized crop
                    face_resized = cv2.resize(face_equalized, (200, 200))
                    
                    face_samples.append(face_resized)
                    ids.append(label_id)

            except Exception as e:
                print(f" Skipping {image_name}: {e}")
                continue

        label_id += 1

    return face_samples, ids, id_map

# --- Gather data ---
faces, ids, id_map = get_images_and_labels(DATASET_PATH)

if not faces:
    print("\n No faces found! Check your dataset structure.")
    exit()

# --- Train model ---
print(f"\n Training LBPH model on {len(faces)} face samples...")
recognizer.train(faces, np.array(ids))

# --- Save trained model and ID map ---
recognizer.save('lbph_model.yml')
with open('id_map.pickle', 'wb') as f:
    pickle.dump(id_map, f)

print("\n Training complete!")
print(f" Model saved as 'lbph_model.yml'")
print(f" ID map saved as 'id_map.pickle'")