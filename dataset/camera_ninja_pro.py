import cv2
import numpy as np
from ultralytics import YOLO
import random
import math
import time

model = YOLO("runs/detect/train7/weights/best.pt")
cap = cv2.VideoCapture(0)

effect_active = False
effect_timer = 0
effect_center = (0, 0)

# ---------------- FLASH EFFECT ----------------
def screen_flash(frame):
    overlay = frame.copy()
    overlay[:] = (255, 255, 255)
    return cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

# ---------------- SPEED LINES ----------------
def draw_speed_lines(frame, center):
    h, w = frame.shape[:2]
    for _ in range(20):
        angle = random.uniform(0, 2 * math.pi)
        length = random.randint(100, 300)
        x2 = int(center[0] + length * math.cos(angle))
        y2 = int(center[1] + length * math.sin(angle))
        cv2.line(frame, center, (x2, y2), (255, 255, 255), 2)

# ---------------- ENERGY BALL ----------------
def draw_energy_ball(frame, center, radius):
    for r in range(radius, 0, -5):
        alpha = r / radius
        color = (255, int(200*alpha), 0)
        cv2.circle(frame, center, r, color, 2)

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.75)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,255), 2)

            # ถ้าเป็น DRAGON → ปล่อยท่า
            if label == "DRAGON" and not effect_active:
                effect_active = True
                effect_timer = 20
                effect_center = (center_x, center_y)

    if effect_active:
        effect_timer -= 1

        # แฟลชจอ 2 เฟรมแรก
        if effect_timer > 18:
            frame = screen_flash(frame)

        # เส้นสปีด
        draw_speed_lines(frame, effect_center)

        # พลังงานรวมตัว
        radius = 50 + (20 - effect_timer) * 5
        draw_energy_ball(frame, effect_center, radius)

        cv2.putText(frame,
                    "JUTSU!",
                    (effect_center[0]-100, effect_center[1]-80),
                    cv2.FONT_HERSHEY_DUPLEX,
                    2,
                    (0,255,255),
                    3)

        if effect_timer <= 0:
            effect_active = False

    cv2.imshow("NARUTO STYLE MODE", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()