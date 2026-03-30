import os
import requests
import time

# Determine base directory
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
# Path to parking spot
INPUT_FOLDER = os.path.join(BASE_DIR, "input_images")

SERVER_URL = "http://127.0.0.1:5000/predict"

# Set that controll what files has been sent
processed_files = set()

while True:
    # Todo: channge the watcher to wathch for a google drive folder instead of a local folder.
    # Get all files in INPUT_FOLDER
    files = os.listdir(INPUT_FOLDER)

    for filename in files:
        # Check that the files is images
        if filename.lower().endswith((".jpg", ".png", ".jpeg")):
            # Open file that has not already been sent
            if filename not in processed_files:

                filepath = os.path.join(INPUT_FOLDER, filename)

                print(f"Sending {filename} to server...")
                # Send HTTP POST
                with open(filepath, "rb") as img:
                    response = requests.post(
                        SERVER_URL,
                        files={"image": img}
                    )

                print("Server response:", response.json())
                # Add file in set
                processed_files.add(filename)

    time.sleep(2)
