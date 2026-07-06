import cv2
import os

image_folder = "../dataset/kitti/data_object_image_2/training/image_2"

image_files = sorted(os.listdir(image_folder))

first_image = os.path.join(image_folder, image_files[0])

image = cv2.imread(first_image)

if image is None:
    print("Failed to load image.")
else:
    print("Image loaded successfully!")
    print("Image Shape:", image.shape)

    cv2.imshow("KITTI Image", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()