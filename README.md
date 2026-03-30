# Drone Parking Detection

This project explores how computer vision and machine learning can be used to detect parking occupancy from drone images.

The system takes an image of a parking area and determines whether each parking space is occupied or free.


## Features

- Detects parking occupancy from aerial images
- Uses a region-based approach (predefined parking spots)
- Backend API built with Flask
- Automatic image upload using a watcher script
- Web dashboard to visualize results (green = free, red = occupied)

## How it works

1. A drone (or simulated input) captures an image
2. The image is sent to a Flask server
3. A vision model processes the image
4. Each parking space is classified as:
   - Free
   - Occupied
5. Results are returned as JSON
6. The dashboard displays the result visually

## Limitations

- Not fully real-time (images are manually uploaded)
- Small dataset
- Drone images are slightly angled, not perfectly top-down
- Model performance depends on image quality

## Report

The full project report is available here:  
[Read the report](Parking-Drone.pdf)