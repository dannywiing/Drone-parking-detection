# this file is using homography transformation to transform the parking lot image rois to a reference image rois.
import os
import cv2
import json
import numpy as np
import matplotlib.pyplot as plt

def get_spotfile(reference_image_index):
    spot_file = f"src/data/spots{reference_image_index}.json"
    
    # get the rois from the reference spot file and convert them to a [4, 2] format
    spots = json.load(open(spot_file, 'r'))
    rois = list(spots["spots"])
    converted_rois = []
    for roi in rois:
        id, x1, y1, x2, y2 = roi.values()
        current_roi = [[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]]
        converted_rois.append(current_roi)
    return converted_rois


# Todo: make this function work, it should take in an image and a reference image index, and return the transformed image.
def homography_transform(reference_image_index, image) -> list:

    converted_rois = get_spotfile(reference_image_index)

    

    print(converted_rois)
    reference_image = cv2.imread(f"src/data/test_bilder/test3.jpg")
    print(f"Reference image shape: {reference_image.shape}")
    # reference_image = cv2.imread(f"src/data/reference_images/parkering{reference_image_index}.png")

    return sift_transform_og(image, reference_image, converted_rois)


def sift_transform_og(image, reference_image, rois):
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    reference_gray = cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(image_gray, None)
    kp2, des2 = sift.detectAndCompute(reference_gray, None)

    print(f"Keypoints - new image: {len(kp1)}, reference: {len(kp2)}")

    if des1 is None or des2 is None:
        return []

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)

    # Lowe's ratio test
    good = [m for m, n in matches if m.distance < 0.72 * n.distance]
    if len(good) < 6:
        return []

    # kp1 = new image (query), kp2 = reference (train)
    src_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)  # reference points
    dst_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)  # new image points

    # H maps reference -> new image
    H_ref_to_img, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
    if H_ref_to_img is None or mask is None or int(mask.sum()) < 4:
        return []

    rois_arr = np.float32(rois).reshape(-1, 1, 2)
    transformed_rois = cv2.perspectiveTransform(rois_arr, H_ref_to_img).reshape(-1, 4, 2)

    # Filter ROIs with any corner outside image bounds
    h, w = image_gray.shape[:2]
    valid = (
        (transformed_rois[:, :, 0] >= 0) & (transformed_rois[:, :, 0] < w) &
        (transformed_rois[:, :, 1] >= 0) & (transformed_rois[:, :, 1] < h)
    ).all(axis=1)

    return transformed_rois[valid]

    
def plot_image_with_rois(image, rois, figsize=(14, 8)):
    img_copy = image.copy()
    for roi in rois:
        pts = roi.astype(int)
        cv2.polylines(img_copy, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
    
    # Convert BGR to RGB for matplotlib
    img_rgb = cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=figsize)
    plt.imshow(img_rgb)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


# test the transformation
if __name__ == "__main__":

    image = cv2.imread("src/data/test_bilder/test2.jpg")
    print(f"Input image shape: {image.shape}")



    # reference_image = cv2.imread(f"src/data/reference_images/parkering1.png")
    # print(f"Reference image shape: {reference_image.shape}")
    # reference_rois = get_spotfile(1)
    # reference_rois = np.array(reference_rois)

    # plot_image_with_rois(reference_image, reference_rois)

    transformed_rois = homography_transform(1, image)

    print(transformed_rois)

    plot_image_with_rois(image, transformed_rois)