from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

image_path = "../dataset/kitti/data_object_image_2/training/image_2/000000.png"

results = model(image_path)

annotated_image = results[0].plot()

cv2.imwrite("../outputs/detected_image.png", annotated_image)

print("Detection completed successfully!")
print("Output saved in outputs/detected_image.png")