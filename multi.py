import cv2
import numpy as np
from preprocessing import _to_grayscale_array
from predict import load_models, predict_new_image


def predict_number(image, models):
    gray = _to_grayscale_array(image)
    # تصغير الصور الكبيرة
    scale = min(1.0, 1200 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # نخلي الرقم فاتح والخلفية غامقة
    if np.median(gray) > 127:
        gray = 255 - gray
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # كل شكل منفصل = رقم
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if n <= 1:
        return ""
    tallest = stats[1:, cv2.CC_STAT_HEIGHT].max()
    ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_HEIGHT] >= 0.4 * tallest]
    ids.sort(key=lambda i: stats[i, cv2.CC_STAT_LEFT])  # من الشمال لليمين

    result = ""
    for i in ids:
        x, y, w, h = stats[i, :4]
        digit = np.where(labels[y:y+h, x:x+w] == i, gray[y:y+h, x:x+w], 0).astype(np.uint8)
        digit = np.pad(digit, max(w, h) // 3 + 4)
        result += str(predict_new_image(digit, models)["predicted_digit"])
    return result
