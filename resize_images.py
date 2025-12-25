import cv2, os

base_path = "images_db"
for person in os.listdir(base_path):
    person_path = os.path.join(base_path, person)
    if not os.path.isdir(person_path): continue
    for img_name in os.listdir(person_path):
        path = os.path.join(person_path, img_name)
        img = cv2.imread(path)
        if img is None: continue
        resized = cv2.resize(img, (200, 200))
        cv2.imwrite(path, resized)
print(" All images resized to 200x200 pixels.")
