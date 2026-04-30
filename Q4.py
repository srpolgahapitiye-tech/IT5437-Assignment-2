# ==========================================
# Q3 (d)
# Use ORB Matches to Compute Homography
# Warp Image1 -> Image2 Perspective
# Show Warped + Difference Image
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
# ORB Detector
# ------------------------------------------
orb = cv2.ORB_create(nfeatures=2000)

kp1, des1 = orb.detectAndCompute(gray1, None)
kp2, des2 = orb.detectAndCompute(gray2, None)

# ------------------------------------------
# Match Descriptors
# ------------------------------------------
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = bf.match(des1, des2)

# Sort by best distance
matches = sorted(matches, key=lambda x: x.distance)

print("Total Matches:", len(matches))

# ------------------------------------------
# Keep Best Matches
# ------------------------------------------
good_matches = matches[:150]

# ------------------------------------------
# Extract Matched Points
# ------------------------------------------
src_pts = np.float32(
    [kp1[m.queryIdx].pt for m in good_matches]
).reshape(-1,1,2)

dst_pts = np.float32(
    [kp2[m.trainIdx].pt for m in good_matches]
).reshape(-1,1,2)

# ------------------------------------------
# Compute Homography using RANSAC
# ------------------------------------------
H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

print("Homography Matrix:")
print(H)

# ------------------------------------------
# Warp Image1 to Image2 View
# ------------------------------------------
h, w = img2.shape[:2]

warped = cv2.warpPerspective(img1, H, (w, h))

# ------------------------------------------
# Difference Image
# ------------------------------------------
diff = cv2.absdiff(warped, img2)

gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(gray_diff, 30, 255, cv2.THRESH_BINARY)

# ------------------------------------------
# Draw Matches
# ------------------------------------------
match_img = cv2.drawMatches(
    img1, kp1,
    img2, kp2,
    good_matches[:50],
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

# ------------------------------------------
# Show Results
# ------------------------------------------
cv2.imshow("ORB Matches", match_img)
cv2.imshow("Warped Image", warped)
cv2.imshow("Difference Gray", gray_diff)
cv2.imshow("Difference Binary", thresh)

cv2.waitKey(0)
cv2.destroyAllWindows()

# ------------------------------------------
# Save Results
# ------------------------------------------
cv2.imwrite("orb_matches_d.jpg", match_img)
cv2.imwrite("warped_orb.jpg", warped)
cv2.imwrite("difference_gray_d.jpg", gray_diff)
cv2.imwrite("difference_binary_d.jpg", thresh)

print("Saved:")
print("orb_matches_d.jpg")
print("warped_orb.jpg")
print("difference_gray_d.jpg")
print("difference_binary_d.jpg")