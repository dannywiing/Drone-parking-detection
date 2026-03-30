import json
import os

# Load annotations
with open("src/data/annotations.json") as f:
    data = json.load(f)

# Data structure in annotations.json
def convert_split(split_name):
    # Create labels folder if it doesnt exist
    os.makedirs(f"dataset/labels/{split_name}", exist_ok=True)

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

                # If polygon has less than 3 points
                if len(polygon) < 3:
                    continue

                class_id = 1 if occupied else 0

                # Flatten polygon correctly
                polygon_flat = []
                for point in polygon:
                    x, y = point
                    # Coordinates are already normalized (0-1) in annotations.json
                    # No need to divide by image size
                    polygon_flat.append(str(round(x, 6)))
                    polygon_flat.append(str(round(y, 6)))

                # Write correct YOLO segmentation line
                f.write(f"{class_id} " + " ".join(polygon_flat) + "\n")

convert_split("train")
convert_split("valid")
convert_split("test")