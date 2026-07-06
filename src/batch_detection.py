from ultralytics import YOLO
import cv2
import os

model = YOLO("yolov8n.pt")

input_folder = "../dataset/kitti/data_object_image_2/training/image_2"
output_folder = "../outputs"

os.makedirs(output_folder, exist_ok=True)

image_files = sorted(os.listdir(input_folder))

for image_name in image_files:

    image_path = os.path.join(input_folder, image_name)

    results = model(image_path)

    annotated_image = results[0].plot()

    output_path = os.path.join(output_folder, image_name)

    cv2.imwrite(output_path, annotated_image)

print("All images processed successfully!")