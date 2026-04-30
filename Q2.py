# ==========================================
# Q3 (b) Difference Image after Warping
# Subtract warped image from second image
# ==========================================

import cv2
import numpy as np

# ------------------------------------------
# Load Images
# ------------------------------------------
img2 = cv2.imread("c2.jpg")
warped = cv2.imread("warped_manual.jpg")   # output from section (a)

if img2 is None or warped is None:
    print("Error loading images")
    exit()

# ------------------------------------------
# Resize if needed (match same size)
# ------------------------------------------
if img2.shape != warped.shape:
    warped = cv2.resize(warped, (img2.shape[1], img2.shape[0]))

# ------------------------------------------
# Compute Absolute Difference
# ------------------------------------------
diff = cv2.absdiff(warped, img2)

# ------------------------------------------
# Convert to Gray
# ------------------------------------------
gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

# ------------------------------------------
# Threshold to highlight changes
# ------------------------------------------
_, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)

# ------------------------------------------
# Morphological cleanup
# ------------------------------------------
kernel = np.ones((3,3), np.uint8)
thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
thresh = cv2.dilate(thresh, kernel, iterations=1)

# ------------------------------------------
# Find contours of differences
# ------------------------------------------
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

result = img2.copy()

for cnt in contours:
    area = cv2.contourArea(cnt)

    if area > 20:   # ignore tiny noise
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(result, (x,y), (x+w,y+h), (0,0,255), 2)

# ------------------------------------------
# Show Results
# ------------------------------------------
cv2.imshow("Warped Image", warped)
cv2.imshow("Original Image 2", img2)
cv2.imshow("Difference Gray", gray)
cv2.imshow("Threshold Difference", thresh)
cv2.imshow("Detected Differences", result)

cv2.waitKey(0)
cv2.destroyAllWindows()

# ------------------------------------------
# Save Results
# ------------------------------------------
cv2.imwrite("difference_gray.jpg", gray)
cv2.imwrite("difference_binary.jpg", thresh)
cv2.imwrite("difference_boxes.jpg", result)

print("Saved:")
print("difference_gray.jpg")
print("difference_binary.jpg")
print("difference_boxes.jpg")