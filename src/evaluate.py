from ultralytics import YOLO
import cv2
import time

model = YOLO("yolov8n.pt")

video_path = "../videos/road.mp4"

cap = cv2.VideoCapture(video_path)

frame_count = 0
object_count = 0
confidence_sum = 0

start_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    results = model(frame, verbose=False)

    boxes = results[0].boxes

    object_count += len(boxes)

    for box in boxes:
        confidence_sum += float(box.conf)

end_time = time.time()

cap.release()

processing_time = end_time - start_time

fps = frame_count / processing_time

average_confidence = confidence_sum / object_count if object_count else 0

print("Frames Processed :", frame_count)
print("Objects Detected :", object_count)
print("Average Confidence :", round(average_confidence, 2))
print("Processing Time :", round(processing_time, 2), "seconds")
print("FPS :", round(fps, 2))