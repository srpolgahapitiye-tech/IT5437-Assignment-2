# ==========================================
# Q3 (a) Manual Corresponding Points Method
# Compute Homography and Warp c1 -> c2
# ==========================================

import cv2
import numpy as np

# ------------------------------------------
# Load Images
# ------------------------------------------
img1 = cv2.imread("c1.jpg")   # first circuit board
img2 = cv2.imread("c2.jpg")   # second circuit board

if img1 is None or img2 is None:
    print("Error loading images")
    exit()

# ------------------------------------------
# Resize for easier display (optional)
# ------------------------------------------
scale = 0.3
img1 = cv2.resize(img1, None, fx=scale, fy=scale)
img2 = cv2.resize(img2, None, fx=scale, fy=scale)

# ------------------------------------------
# Global variables
# ------------------------------------------
points1 = []
points2 = []

# ------------------------------------------
# Mouse click function for image1
# ------------------------------------------
def click_img1(event, x, y, flags, param):
    global points1
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points1) < 6:
            points1.append([x, y])
            cv2.circle(img1_copy, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(img1_copy, str(len(points1)), (x+5, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1)

# ------------------------------------------
# Mouse click function for image2
# ------------------------------------------
def click_img2(event, x, y, flags, param):
    global points2
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points2) < 6:
            points2.append([x, y])
            cv2.circle(img2_copy, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(img2_copy, str(len(points2)), (x+5, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1)

# ------------------------------------------
# Make copies
# ------------------------------------------
img1_copy = img1.copy()
img2_copy = img2.copy()

# ------------------------------------------
# Select points in Image 1
# ------------------------------------------
cv2.namedWindow("Image 1")
cv2.setMouseCallback("Image 1", click_img1)

print("Click 6 corresponding points on Image 1")

while True:
    cv2.imshow("Image 1", img1_copy)
    key = cv2.waitKey(1)

    if len(points1) == 6:
        break
    if key == 27:
        exit()

cv2.destroyWindow("Image 1")

# ------------------------------------------
# Select points in Image 2
# ------------------------------------------
cv2.namedWindow("Image 2")
cv2.setMouseCallback("Image 2", click_img2)

print("Click same 6 corresponding points on Image 2")

while True:
    cv2.imshow("Image 2", img2_copy)
    key = cv2.waitKey(1)

    if len(points2) == 6:
        break
    if key == 27:
        exit()

cv2.destroyWindow("Image 2")

# ------------------------------------------
# Convert to numpy arrays
# ------------------------------------------
pts1 = np.array(points1, dtype=np.float32)
pts2 = np.array(points2, dtype=np.float32)

print("Points Image1:")
print(pts1)

print("Points Image2:")
print(pts2)

# ------------------------------------------
# Compute Homography
# ------------------------------------------
H, status = cv2.findHomography(pts1, pts2, cv2.RANSAC)

print("Homography Matrix:")
print(H)

# ------------------------------------------
# Warp Image1 to Image2 Perspective
# ------------------------------------------
height, width = img2.shape[:2]

warped = cv2.warpPerspective(img1, H, (width, height))

# ------------------------------------------
# Show Results
# ------------------------------------------
cv2.imshow("Original Image 1", img1)
cv2.imshow("Original Image 2", img2)
cv2.imshow("Warped Image 1 to Image 2", warped)

cv2.waitKey(0)
cv2.destroyAllWindows()

# ------------------------------------------
# Save Result
# ------------------------------------------
cv2.imwrite("warped_manual.jpg", warped)

print("Warped image saved as warped_manual.jpg")