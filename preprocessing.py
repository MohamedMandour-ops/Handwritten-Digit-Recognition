"""Turn an external photo into an MNIST-like 28x28 image."""
import io
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps


def _to_grayscale_array(image):
    """Accept a path, PIL image, uploaded file object, or NumPy array."""
    if isinstance(image, (str, Path)):
        pil_image = Image.open(image)
    elif isinstance(image, Image.Image):
        pil_image = image.copy()
    elif hasattr(image, "getvalue"):
        pil_image = Image.open(io.BytesIO(image.getvalue()))
    elif hasattr(image, "read"):
        pil_image = Image.open(io.BytesIO(image.read()))
    else:
        arr = np.asarray(image)
        if arr.ndim == 2:
            return np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        pil_image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    pil_image = ImageOps.exif_transpose(pil_image)  # fix rotated phone photos
    return np.asarray(ImageOps.grayscale(pil_image), dtype=np.uint8)


def preprocess_image(image, image_size=28, crop_box=None, debug=False):
    """
    Prepare one external digit in a MNIST-like format:
    dark background, bright digit, proportional 20x20 fit, centered in 28x28.
    If the photo contains a page or several digits, crop the target digit first.
    """
    gray = _to_grayscale_array(image)

    if crop_box is not None:
        left, top, right, bottom = map(int, crop_box)
        left = max(0, left)
        top = max(0, top)
        right = min(gray.shape[1], right)
        bottom = min(gray.shape[0], bottom)
        if right <= left or bottom <= top:
            raise ValueError("Invalid crop_box: use (left, top, right, bottom).")
        gray = gray[top:bottom, left:right]

    if gray.ndim != 2 or min(gray.shape) < 8:
        raise ValueError("Image is too small. Upload a clearer image containing one digit.")

    # Resize very large photos before processing.
    h, w = gray.shape
    scale = min(1.0, 1200.0 / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(
            gray, None, fx=scale, fy=scale,
            interpolation=cv2.INTER_AREA
        )

    # Estimate background from the image border and make the digit bright.
    border = np.concatenate([
        gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]
    ]).astype(np.float32)

    # Typical paper: bright background + dark ink. MNIST: dark background + bright digit.
    if np.median(border) > np.median(gray):
        digit_intensity = 255 - gray
        polarity = "dark ink on light background (inverted)"
    else:
        digit_intensity = gray.copy()
        polarity = "bright digit on dark background"

    # Otsu is used only to locate the digit. Original grayscale intensity is preserved.
    _, binary = cv2.threshold(
        digit_intensity, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Remove tiny isolated noise, but do not remove long lines or choose components.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        raise ValueError("No digit detected. Crop closer to the digit and try again.")

    # Keep components with meaningful area. This preserves disconnected parts
    # such as the dot/upper stroke of some handwritten digits.
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_area = int(areas.max())
    keep = np.zeros_like(binary)

    for component_id in range(1, num_labels):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area >= max(3, int(largest_area * 0.03)):
            keep[labels == component_id] = 255

    ys, xs = np.where(keep > 0)
    if len(xs) == 0:
        raise ValueError(
            "No clear digit detected. Use a closer crop with one digit only."
        )

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    # Add a small margin around the detected digit.
    pad = max(2, int(0.08 * max(x1 - x0, y1 - y0)))
    x0 = max(0, x0 - pad)
    x1 = min(gray.shape[1], x1 + pad)
    y0 = max(0, y0 - pad)
    y1 = min(gray.shape[0], y1 + pad)

    digit = digit_intensity[y0:y1, x0:x1].copy()
    digit[keep[y0:y1, x0:x1] == 0] = 0

    # Fit the digit proportionally inside a 20x20 box, as in MNIST.
    dh, dw = digit.shape
    resize_scale = 20.0 / max(dh, dw)
    new_w = max(1, int(round(dw * resize_scale)))
    new_h = max(1, int(round(dh * resize_scale)))
    interpolation = cv2.INTER_AREA if resize_scale < 1 else cv2.INTER_CUBIC
    digit = cv2.resize(digit, (new_w, new_h), interpolation=interpolation)

    canvas = np.zeros((image_size, image_size), dtype=np.uint8)
    offset_x = (image_size - new_w) // 2
    offset_y = (image_size - new_h) // 2
    canvas[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = digit

    # Center by center of mass, similar to the MNIST image convention.
    moments = cv2.moments(canvas)
    if moments["m00"] > 0:
        center_x = moments["m10"] / moments["m00"]
        center_y = moments["m01"] / moments["m00"]
        shift_x = (image_size - 1) / 2.0 - center_x
        shift_y = (image_size - 1) / 2.0 - center_y
        matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(
            canvas, matrix, (image_size, image_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

    processed = canvas.astype(np.float32) / 255.0

    if debug:
        diagnostics = {
            "input_shape_after_resize": tuple(gray.shape),
            "polarity": polarity,
            "digit_bounds": (x0, y0, x1, y1),
            "kept_components": int(np.sum([
                stats[i, cv2.CC_STAT_AREA] >= max(3, int(largest_area * 0.03))
                for i in range(1, num_labels)
            ])),
            "output_shape": processed.shape
        }
        return processed, diagnostics

    return processed
