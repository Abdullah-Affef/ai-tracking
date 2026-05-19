import cv2
from ultralytics import YOLO

# -----------------------------
# MODEL
# -----------------------------
model = YOLO("yolov8n.pt")

# -----------------------------
# CAMERA
# -----------------------------
cap = cv2.VideoCapture("rtsp://192.168.1.1:7070/webcam")

if not cap.isOpened():
    print("Camera not opened") 
    exit()

# -----------------------------
# STATE (GLOBAL SAFE)
# -----------------------------
locked = False
tracker = None
target_label = ""
target_conf = 0.0
latest_boxes = []
current_frame = None

# smoothing state (NO global keyword needed in loop)
smooth_x = None
smooth_y = None


# -----------------------------
# MOUSE CALLBACK
# -----------------------------
def mouse(event, x, y, flags, param):
    global locked, tracker, target_label, target_conf, current_frame

    if event == cv2.EVENT_LBUTTONDOWN and current_frame is not None:

        best = None
        best_conf = 0

        for (x1, y1, x2, y2, label, conf) in latest_boxes:
            if x1 <= x <= x2 and y1 <= y <= y2:
                if conf > best_conf:
                    best = (x1, y1, x2, y2, label, conf)
                    best_conf = conf

        if best is not None:
            x1, y1, x2, y2, label, conf = best

            tracker = cv2.TrackerCSRT_create()
            tracker.init(current_frame, (x1, y1, x2 - x1, y2 - y1))

            locked = True
            target_label = label
            target_conf = conf

            print(f"LOCKED: {label} ({conf:.2f})")


cv2.namedWindow("HUD")
cv2.setMouseCallback("HUD", mouse)


# -----------------------------
# MAIN LOOP
# -----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        continue

    frame = cv2.resize(frame, (640, 480))
    current_frame = frame.copy()

    h, w = frame.shape[:2]
    latest_boxes.clear()

    # -----------------------------
    # YOLO DETECTION
    # -----------------------------
    results = model(frame, verbose=False)[0]

    for box in results.boxes:

        conf = float(box.conf.item())
        if conf < 0.25:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = model.names[int(box.cls.item())]

        latest_boxes.append((x1, y1, x2, y2, label, conf))

        if not locked:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}",
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2)

    # -----------------------------
    # TRACKING
    # -----------------------------
    if locked and tracker is not None:

        success, bbox = tracker.update(frame)

        if success:

            x, y, bw, bh = map(int, bbox)

            cx = x + bw // 2
            cy = y + bh // 2

            # -----------------------------
            # SMOOTHING (NO GLOBAL KEYWORD NEEDED)
            # -----------------------------
            smooth_x = cx if smooth_x is None else int(0.2 * cx + 0.8 * smooth_x)
            smooth_y = cy if smooth_y is None else int(0.2 * cy + 0.8 * smooth_y)

            # draw box
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 0, 255), 2)

            # center marker (smoothed)
            cv2.circle(frame, (smooth_x, smooth_y), 5, (0, 0, 255), -1)

            # fake distance estimate
            area = bw * bh
            dist = int(50000 / area) if area > 0 else 0

            # -----------------------------
            # HUD INFO
            # -----------------------------
            cv2.putText(frame, "[LOCKED]", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(frame, f"TARGET: {target_label}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.putText(frame, f"CONF: {target_conf:.2f}", (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.putText(frame, f"DIST: {dist}", (20, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        else:
            locked = False
            tracker = None
            smooth_x, smooth_y = None, None

    # -----------------------------
    # HUD CROSSHAIR
    # -----------------------------
    cv2.circle(frame, (w // 2, h // 2), 10, (0, 255, 0), 1)
    cv2.line(frame, (w//2 - 15, h//2), (w//2 + 15, h//2), (0, 255, 0), 1)
    cv2.line(frame, (w//2, h//2 - 15), (w//2, h//2 + 15), (0, 255, 0), 1)

    # -----------------------------
    # SHOW
    # -----------------------------
    cv2.imshow("HUD", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

    if key == ord('c'):
        locked = False
        tracker = None
        smooth_x, smooth_y = None, None
        print("RESET")

# -----------------------------
# CLEANUP
# -----------------------------
cap.release()
cv2.destroyAllWindows()