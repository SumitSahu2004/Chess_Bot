import cv2
import numpy as np

# ---- Load Image ----
img = cv2.imread("chessboard.jpg")
orig = img.copy()
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ---- Step 1: Preprocessing ----
blur = cv2.GaussianBlur(gray, (5, 5), 0)
_, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
edges = cv2.Canny(thresh, 50, 150, apertureSize=3)

# Dilation to close gaps
kernel = np.ones((3, 3), np.uint8)
dilated = cv2.dilate(edges, kernel, iterations=1)

# ---- Step 2: Detect Lines using Hough Transform ----
lines = cv2.HoughLinesP(dilated, 1, np.pi / 180, 150, minLineLength=100, maxLineGap=20)
line_img = np.zeros_like(img)
if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(line_img, (x1, y1), (x2, y2), (255, 255, 255), 1)

# ---- Step 3: Find the biggest quadrilateral (chessboard outline) ----
gray_line = cv2.cvtColor(line_img, cv2.COLOR_BGR2GRAY)
contours, _ = cv2.findContours(gray_line, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)

board_cnt = None
for c in contours:
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) == 4:
        board_cnt = approx
        break

if board_cnt is None:
    raise ValueError("Chessboard contour not found. Try adjusting thresholds or lighting conditions.")

# Draw contour on original image
cv2.drawContours(img, [board_cnt], -1, (0, 255, 0), 3)

# ---- Step 4: Perspective Transform ----
def reorder(pts):
    pts = pts.reshape((4, 2))
    new = np.zeros((4, 1, 2), dtype=np.float32)
    add = pts.sum(1)
    new[0] = pts[np.argmin(add)]  # top-left
    new[3] = pts[np.argmax(add)]  # bottom-right
    diff = np.diff(pts, axis=1)
    new[1] = pts[np.argmin(diff)]  # top-right
    new[2] = pts[np.argmax(diff)]  # bottom-left
    return new

pts1 = reorder(board_cnt)
side = 800
pts2 = np.float32([[0, 0], [side, 0], [side, side], [0, side]])
matrix = cv2.getPerspectiveTransform(pts1, pts2)
warped = cv2.warpPerspective(orig, matrix, (side, side))

# ---- Step 5: Divide into 64 squares ----
sq_size = side // 8
square_centers = []
for i in range(8):
    for j in range(8):
        x = j * sq_size + sq_size // 2
        y = i * sq_size + sq_size // 2
        square_centers.append((x, y))
        cv2.circle(warped, (x, y), 5, (0, 0, 255), -1)

# ---- Step 6: Map squares back to the original image ----
inv_matrix = cv2.getPerspectiveTransform(pts2, pts1)
mapped_points = cv2.perspectiveTransform(np.array([square_centers], dtype=np.float32), inv_matrix)[0]

mapped_img = orig.copy()
for pt in mapped_points:
    x, y = map(int, pt)
    cv2.circle(mapped_img, (x, y), 5, (255, 0, 0), -1)

# ---- Step 7: Combine results side by side ----
edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
combined_top = np.hstack((cv2.resize(orig, (400, 400)),
                          cv2.resize(edges_bgr, (400, 400))))
combined_bottom = np.hstack((cv2.resize(warped, (400, 400)),
                             cv2.resize(mapped_img, (400, 400))))
final_display = np.vstack((combined_top, combined_bottom))

# ---- Display ----
cv2.imshow("Pipeline: Original | Canny | Warped | Mapped", final_display)
cv2.waitKey(0)
cv2.destroyAllWindows()
