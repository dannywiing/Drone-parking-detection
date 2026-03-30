from flask import Flask, request, jsonify
import os
import json
import cv2
from flask_cors import CORS
import sys
import torch
import torchvision.transforms as transforms

# Add project root so Python can find src modules
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(ROOT_DIR)

# Import RCNN model
from src.vision.rcnn import rcnn_cardetector


# Create Flask application
app = Flask(__name__)
CORS(app)

# Load RCNN model (trained on our parking dataset)
# Student note: RCNN predicts if a parking spot is occupied or free
MODEL_PATH = os.path.join(ROOT_DIR, "src", "vision", "weights", "rcnn_weights.pth")

model = rcnn_cardetector()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# Define folder where to upload images
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Determine base directory
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# Path to parking spots file
SPOTS_PATH = os.path.join(BASE_DIR, "data", "spots3.json")

# Load predefined parking spot coordinates
with open(SPOTS_PATH, "r") as f:
    SPOTS = json.load(f)

# Transform image to tensor 
transform = transforms.ToTensor()

# Main image processing function
def process_image(filepath):

    # Load image
    img = cv2.imread(filepath)

    # Convert image to RGB (PyTorch models expect RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Convert image to tensor
    img_tensor = transform(img_rgb).unsqueeze(0)

    # RCNN requires both the image and ROIs (regions of interest)
    # Our ROIs are the predefined parking spots
    rois = []

    # Iterate over parking spots
    for spot in SPOTS["spots"]:

        x1 = spot["x1"]
        y1 = spot["y1"]
        x2 = spot["x2"]
        y2 = spot["y2"]

        # Add parking coordinates as ROI
        rois.append([
            0,  
            x1,
            y1,
            x2,
            y2
        ])

    rois_tensor = torch.tensor(rois).float()

    # Model predicts occupancy for each parking ROI
    with torch.no_grad():
        outputs = model(img_tensor, rois_tensor)

    # Convert model output to predictions
    preds = torch.argmax(outputs, dim=1)

    spots = []

    # Iterate over parking spots again to assign prediction results
    for i, spot in enumerate(SPOTS["spots"]):

        x1 = spot["x1"]
        y1 = spot["y1"]
        x2 = spot["x2"]
        y2 = spot["y2"]

        spot_id = spot["id"]

        prob = preds[i].item()

        if prob > 0.5:
            status = "occupied"
        else:
            status = "free"

        # Store result
        spots.append({
            "id": spot_id,
            "status": status,
            "confidence": 0.9
        })

        # Draw rectangle for visualization
        color = (0,0,255) if status == "occupied" else (0,255,0)

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

    # Save latest processed image for dashboard
    STATIC_FOLDER = os.path.join(BASE_DIR, "server", "static")
    os.makedirs(STATIC_FOLDER, exist_ok=True)

    latest_path = os.path.join(STATIC_FOLDER, "latest.jpg")
    cv2.imwrite(latest_path, img)

    return {
        "spots": spots
    }


# API endpoint for prediction
@app.route("/predict", methods=["POST"])
def predict():

    # Validate if there is a file
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    image = request.files["image"]

    # Construct full file path for storage
    filepath = os.path.join(UPLOAD_FOLDER, image.filename)

    image.save(filepath)

    print("Saved image to:", filepath)

    # Process the saved image
    result = process_image(filepath)

    global LATEST_RESULT

    # Store latest result in memory
    LATEST_RESULT = result

    return jsonify(result)


# Store last prediction
LATEST_RESULT = {}


@app.route("/latest_result")
def latest_result():
    # Return latest stored parking result
    return jsonify(LATEST_RESULT)


# Endpoint to return parking spot coordinates
@app.route("/spots")
def get_spots():

    with open(SPOTS_PATH, "r") as f:
        data = json.load(f)

    return jsonify(data)


# Run Flask server
if __name__ == "__main__":
    app.run(debug=True)