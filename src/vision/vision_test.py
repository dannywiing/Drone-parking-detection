import os
import json
import cv2

BASE_DIR = os.path.dirname(__file__)
SPOTS_PATH = os.path.join(BASE_DIR, "..", "data", "spots.json")

# Load parking spot definitions from JSON file
with open(SPOTS_PATH, "r") as file:
    spots = json.load(file)

print("Number of spots:", len(spots["spots"]))

# Load the reference image
img = cv2.imread(os.path.join(BASE_DIR, "..", "data", "reference", "reference.jpg"))

# Draw rectangles around the defined parking spots
for spot in spots["spots"]:
    x1 = spot["x1"]
    y1 = spot["y1"]
    x2 = spot["x2"] 
    y2 = spot["y2"]

    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

cv2.imshow("Reference Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

gray = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
spot = spots["spots"][1] 
x1 = spot["x1"]
y1 = spot["y1"]
x2 = spot["x2"]
y2 = spot["y2"]
roi = gray[y1:y2, x1:x2]
cv2.imshow("ROI", roi)
cv2.waitKey(0)
cv2.destroyAllWindows()