# ==========================================
# Q3 (c) Use ORB to Detect Keypoints,
# Match Descriptors and Display Matches
# ==========================================

import cv2
import numpy as np

# ------------------------------------------
# Load Images
# ------------------------------------------
img1 = cv2.imread("c1.jpg")
img2 = cv2.imread("c2.jpg")

if img1 is None or img2 is None:
    print("Error loading images")
    exit()

# ------------------------------------------
# Convert to Gray
# ------------------------------------------
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# ------------------------------------------
# Create ORB Detector
# ------------------------------------------
orb = cv2.ORB_create(
    nfeatures=1500,
    scaleFactor=1.2,
    nlevels=8
)

# ------------------------------------------
# Detect Keypoints + Descriptors
# ------------------------------------------
kp1, des1 = orb.detectAndCompute(gray1, None)
kp2, des2 = orb.detectAndCompute(gray2, None)

print("Image 1 Keypoints :", len(kp1))
print("Image 2 Keypoints :", len(kp2))

# ------------------------------------------
# Match Descriptors
# ------------------------------------------
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

matches = bf.match(des1, des2)

# Sort Best Matches
matches = sorted(matches, key=lambda x: x.distance)

print("Total Matches :", len(matches))

# ------------------------------------------
# Draw Best 50 Matches
# ------------------------------------------
match_img = cv2.drawMatches(
    img1, kp1,
    img2, kp2,
    matches[:50],
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

# ------------------------------------------
# Show Keypoints Separately
# ------------------------------------------
img1_kp = cv2.drawKeypoints(
    img1, kp1, None,
    color=(0,255,0),
    flags=0
)

img2_kp = cv2.drawKeypoints(
    img2, kp2, None,
    color=(0,255,0),
    flags=0
)

# ------------------------------------------
# Display Results
# ------------------------------------------
cv2.imshow("Image 1 Keypoints", img1_kp)
cv2.imshow("Image 2 Keypoints", img2_kp)
cv2.imshow("ORB Matches", match_img)

cv2.waitKey(0)
cv2.destroyAllWindows()

# ------------------------------------------
# Save Outputs
# ------------------------------------------
cv2.imwrite("img1_keypoints.jpg", img1_kp)
cv2.imwrite("img2_keypoints.jpg", img2_kp)
cv2.imwrite("orb_matches.jpg", match_img)

print("Saved:")
print("img1_keypoints.jpg")
print("img2_keypoints.jpg")
print("orb_matches.jpg")