import cv2
import csv
import math
import time
from ultralytics import YOLO

# -------------------- CONFIG --------------------
VIDEO_PATH = "data/traffic.mp4"
OUTPUT_PATH = "output_traffic.mp4"
SPEED_LIMIT = 50        # km/h
METER_PER_PIXEL = 0.2
# Lane boundaries (6 lanes)
LANE_X = [150, 300, 450, 600, 750, 900]
MAX_HISTORY = 5
# ------------------------------------------------

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

# Get video properties for output
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (frame_width, frame_height))

# Tracking history
vehicle_history = {}   # track_id -> [(cx, cy, time)]
vehicle_lane = {}

overspeed_count = 0
lane_violation_count = 0

csv_file = open("violations.csv", "w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["Timestamp(s)", "Vehicle_ID", "Speed(km/h)", "Violation_Type"])

VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorbike, bus, truck

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # -------- YOLO + BYTETrack --------
    results = model.track(
        frame,
        persist=True,
        conf=0.4,
        classes=VEHICLE_CLASSES,
        tracker="bytetrack.yaml"
    )

    if results[0].boxes is None:
        out.write(frame)
        cv2.imshow("Traffic Monitoring", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    for box in results[0].boxes:
        if box.id is None:
            continue

        track_id = int(box.id[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        now = time.time()

        # -------- HISTORY --------
        if track_id not in vehicle_history:
            vehicle_history[track_id] = []

        vehicle_history[track_id].append((cx, cy, now))
        if len(vehicle_history[track_id]) > MAX_HISTORY:
            vehicle_history[track_id].pop(0)

        speed = 0
        violation = None

        # -------- SPEED --------
        if len(vehicle_history[track_id]) >= 2:
            x1p, y1p, t1 = vehicle_history[track_id][-2]
            x2p, y2p, t2 = vehicle_history[track_id][-1]

            dist_px = math.hypot(x2p - x1p, y2p - y1p)
            dist_m = dist_px * METER_PER_PIXEL
            dt = t2 - t1

            if dt > 0:
                speed = (dist_m / dt) * 3.6
                if speed > SPEED_LIMIT:
                    violation = "Over-speeding"
                    overspeed_count += 1
                    timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    csv_writer.writerow([round(timestamp, 2), track_id, round(speed, 1), violation])

        # -------- LANE --------
        lane = 1
        for i, x in enumerate(LANE_X):
            if cx < x:
                lane = i + 1
                break
        else:
            lane = len(LANE_X) + 1  # last lane if beyond all

        if track_id not in vehicle_lane:
            vehicle_lane[track_id] = lane
        elif lane != vehicle_lane[track_id]:
            violation = "Lane Violation"
            lane_violation_count += 1
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            csv_writer.writerow([round(timestamp, 2), track_id, "-", violation])
            vehicle_lane[track_id] = lane

        # -------- DRAW VEHICLE --------
        color = (0, 255, 0)
        if violation == "Over-speeding":
            color = (0, 0, 255)
        elif violation == "Lane Violation":
            color = (0, 165, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"ID {track_id} | {int(speed)} km/h | Lane {lane}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # -------- UI (6 lanes) --------
    for x in LANE_X:
        cv2.line(frame, (x, 0), (x, frame.shape[0]), (255, 255, 0), 3)

    # -------- FPS & Stats --------
    curr_time = time.time()
    fps_disp = 1 / (curr_time - prev_time)
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {fps_disp:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Over-speeding: {overspeed_count}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(frame, f"Lane Violations: {lane_violation_count}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

    out.write(frame)
    cv2.imshow("Traffic Monitoring", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
csv_file.close()
cv2.destroyAllWindows()
print("Output saved to:", OUTPUT_PATH)
