import os 
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
import cv2
import time
import pandas as pd
from ultralytics import YOLO
from collections import defaultdict, deque

class VehicleTracker:
    def __init__(self, model_path='yolov8n.pt'):
        self.model = YOLO(model_path)
        self.line = [(0, 350), (1280, 350)]  # Single horizontal line
        self.logged_ids = set()
        self.in_count = 0
        self.out_count = 0
        self.vehicle_types = defaultdict(int)
        self.track_history = defaultdict(lambda: deque(maxlen=30))

    def is_crossing_direction(self, track_points):
        if len(track_points) < 2:
            return None
        _, y1 = track_points[-2]
        _, y2 = track_points[-1]
        if y1 < self.line[0][1] and y2 >= self.line[0][1]:
            return "out"  # Downward crossing
        elif y1 > self.line[0][1] and y2 <= self.line[0][1]:
            return "in"   # Upward crossing
        return None

    def process_video(self, input_path, output_path, display=False):
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise IOError("Error opening video file")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = self.model.track(frame, persist=True, classes=[2, 3, 5, 7], verbose=False)

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                ids = results[0].boxes.id.cpu().numpy().astype(int)
                class_ids = results[0].boxes.cls.cpu().numpy().astype(int)

                for box, obj_id, cls_id in zip(boxes, ids, class_ids):
                    x1, y1, x2, y2 = map(int, box)
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                    self.track_history[obj_id].append((cx, cy))
                    label = self.model.names[cls_id]
                    color = (0, 255, 0)

                    if obj_id not in self.logged_ids:
                        direction = self.is_crossing_direction(self.track_history[obj_id])
                        if direction == "in":
                            self.in_count += 1
                            self.vehicle_types[label] += 1
                            self.logged_ids.add(obj_id)
                            color = (0, 0, 255)
                        elif direction == "out":
                            self.out_count += 1
                            self.vehicle_types[label] += 1
                            self.logged_ids.add(obj_id)
                            color = (255, 0, 0)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f'{label} ID:{obj_id}', (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Draw the single crossing line
            cv2.line(frame, self.line[0], self.line[1], (0, 255, 255), 2)

            out.write(frame)
            if display:
                cv2.imshow("Vehicle Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        cap.release()
        out.release()
        if display:
            cv2.destroyAllWindows()

        return {
            "In": self.in_count,
            "Out": self.out_count,
            "VehicleTypes": dict(self.vehicle_types),
            "TotalVehicles": len(self.logged_ids)
        }

def save_stats_to_csv(stats, path="output_files/in_out_log.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame([stats])
    df.to_csv(path, index=False)

def run_vehicle_detection(input_path, output_path, save_csv=True):
    tracker = VehicleTracker(model_path="yolov8n.pt")
    stats = tracker.process_video(input_path, output_path, display=True)
    print("Detection Summary:")
    print(stats)
    if save_csv:
        save_stats_to_csv(stats)

if __name__ == "__main__":
    input_path = "input_files/sample_input.mp4"
    output_path = "output_files/sample_output.mp4"
    run_vehicle_detection(input_path, output_path, save_csv=True)
