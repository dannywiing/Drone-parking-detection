import json
import os

# Load annotations
with open("src/data/annotations.json") as f:
    data = json.load(f)

# Data structure in annotations.json
def convert_split(split_name):
    # Create labels folder if it doesntt exist
    os.makedirs(f"dataset/labels/{split_name}", exist_ok=True)

    # Extract data from the annotations
    file_names = data[split_name]["file_names"]
    rois_list = data[split_name]["rois_list"]
    occupancy_list = data[split_name]["occupancy_list"]

    # Loop through every image
    for i in range(len(file_names)):

        image_name = file_names[i]
        polygons = rois_list[i]
        labels = occupancy_list[i]

        # Replace .JPG with .txt for the label file
        label_path = f"dataset/labels/{split_name}/{image_name.replace('.JPG','.txt')}"

        with open(label_path, "w") as f:
            # Loop through every parking spot in the image
            for polygon, occupied in zip(polygons, labels):

                # Extract the x and y coordinates from the polygon
                xs = [point[0] for point in polygon]
                ys = [point[1] for point in polygon]

                # Convert the coordinates to YOLO format
                x_min = min(xs)
                x_max = max(xs)
                y_min = min(ys)
                y_max = max(ys)

                # Calculate the center, width, and height of the bounding box
                x_center = (x_min + x_max) / 2
                y_center = (y_min + y_max) / 2
                width = x_max - x_min
                height = y_max - y_min

                # Convert True/False to class number
                class_id = 1 if occupied else 0

                # Write the label in YOLO format
                f.write(f"{class_id} {x_center} {y_center} {width} {height}\n")

# Convert all splits
convert_split("train")
convert_split("valid")
convert_split("test")