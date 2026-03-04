import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("runs/detect/train7/weights/best.pt")
cap = cv2.VideoCapture(0)

fire = cv2.imread("fire_effect.png", cv2.IMREAD_UNCHANGED)
smoke = cv2.imread("smoke_effect.png", cv2.IMREAD_UNCHANGED)
lightning = cv2.imread("lightning.png", cv2.IMREAD_UNCHANGED)

def overlay_effect(frame, effect_img):
    h, w = frame.shape[:2]
    effect_img = cv2.resize(effect_img, (w, h))

    if effect_img.shape[2] == 4:
        alpha = effect_img[:, :, 3] / 255.0
        for c in range(3):
            frame[:, :, c] = (
                alpha * effect_img[:, :, c] +
                (1 - alpha) * frame[:, :, c]
            )
    return frame

effect_timer = 0
current_effect = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.7)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            current_effect = label
            effect_timer = 10

    if effect_timer > 0:
        effect_timer -= 1

        if current_effect == "DRAGON":
            frame = overlay_effect(frame, fire)

        elif current_effect == "TIGER":
            frame = overlay_effect(frame, smoke)

        elif current_effect == "BIRD":
            frame = overlay_effect(frame, lightning)

        cv2.putText(frame, current_effect,
                    (100, 200),
                    cv2.FONT_HERSHEY_DUPLEX,
                    3,
                    (255,255,255),
                    3)

    cv2.imshow("ANIME MODE", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()