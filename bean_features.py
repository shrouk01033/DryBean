"""Extract the 16 Dry Bean shape features from a photo of one bean.

The model in dry_bean_mlp.keras was trained on the 16 features of the UCI Dry Bean
dataset (Koklu and Ozkan, 2020). Those features were measured on images taken at one
fixed scale, so a phone photo taken at another distance gives pixel values that are
far outside the training range. We fix that by rescaling the segmented bean to the
dataset's median Area before measuring anything (see calibrate_mask).
"""
import cv2
import numpy as np

# Same order as the dataset columns and the model input. The dataset spells the
# fifth column "AspectRation"; we keep its spelling so the names match the table.
FEATURE_NAMES = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRation",
    "Eccentricity", "ConvexArea", "EquivDiameter", "Extent", "Solidity",
    "roundness", "Compactness", "ShapeFactor1", "ShapeFactor2", "ShapeFactor3",
    "ShapeFactor4",
]

# Median bean Area (in pixels) of Dry_Bean_Dataset.xlsx after removing duplicates.
# validate_features.py re-computes it from the file and checks that it still matches.
TARGET_AREA = 44580.0


def segment_bean(image_bgr):
    """Return a 0/255 mask that contains only the bean (largest blob on the background)."""
    # Work at a moderate size so thresholding is fast and not affected by sensor noise.
    h, w = image_bgr.shape[:2]
    scale = 1000.0 / max(h, w)
    small = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image_bgr
    small = cv2.GaussianBlur(small, (5, 5), 0)

    # Distance of every pixel from the background colour (median of a thin frame around
    # the image). Works for dark and light beans, and does not need to know the polarity.
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    f = max(3, int(0.03 * min(small.shape[:2])))
    frame = np.concatenate([lab[:f].reshape(-1, 3), lab[-f:].reshape(-1, 3),
                            lab[:, :f].reshape(-1, 3), lab[:, -f:].reshape(-1, 3)])
    background = np.median(frame, axis=0)
    # Lightness counts much less than colour: a shadow on white paper is darker but has
    # the paper's colour, a pale bean on white paper is the opposite. A dark bean still
    # shows up because its lightness difference is large.
    diff = lab - background
    diff[..., 0] *= 0.15
    distance = np.linalg.norm(diff, axis=2)
    distance = np.clip(distance * (255.0 / max(distance.max(), 1.0)), 0, 255).astype(np.uint8)

    # Otsu picks the threshold between "background" and "bean" automatically.
    _, mask = cv2.threshold(distance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Remove specks and close small holes (highlights on the bean surface).
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # A large closing joins pale patches of the bean (highlights) to the rest of it.
    big = int(0.06 * max(small.shape[:2])) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (big, big)))

    # Keep only the largest contour and fill it, so there are no holes inside the bean.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No bean found. Use a plain, evenly lit background.")
    biggest = max(contours, key=cv2.contourArea)
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [biggest], -1, 255, thickness=cv2.FILLED)

    share = clean.mean() / 255.0
    if share < 0.005 or share > 0.8:
        raise ValueError("The bean covers %.1f%% of the photo. Take the photo with one bean "
                         "on a plain background." % (100 * share))
    # Back to the original image size.
    if scale < 1:
        clean = cv2.resize(clean, (w, h), interpolation=cv2.INTER_NEAREST)
    return clean


def calibrate_mask(mask, target_area=TARGET_AREA):
    """Rescale the mask so that its Area equals the dataset's median Area.

    Area, Perimeter, the axis lengths and ConvexArea are measured in pixels. Resizing
    the bean to the dataset's typical size puts them on the dataset's scale. The shape
    ratios (AspectRation, Solidity, ...) do not change when we resize.
    Returns the rescaled mask and the scale factor that was used.
    """
    x, y, bw, bh = cv2.boundingRect(mask)
    pad = 5
    crop = mask[max(y - pad, 0):y + bh + pad, max(x - pad, 0):x + bw + pad]
    factor = float(np.sqrt(target_area / (np.count_nonzero(crop))))
    resized = cv2.resize(crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_LINEAR)
    _, resized = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)
    return resized, factor


def outline_length(contour, window=5):
    """Length of the bean outline.

    The outline of a pixel mask is a staircase, and measuring the stairs directly makes
    the perimeter about 5% too long (roundness about 0.09 too low). Averaging each point
    with its neighbours smooths the stairs first. On filled ellipses this matches the true
    perimeter to within about 0.2%.
    """
    points = contour[:, 0, :].astype(np.float64)
    kernel = np.ones(window) / window
    padded = np.concatenate([points[-window:], points, points[:window]])
    smooth = np.stack([np.convolve(padded[:, i], kernel, "same") for i in (0, 1)], axis=1)[window:-window]
    return float(cv2.arcLength(smooth.astype(np.float32).reshape(-1, 1, 2), True))


def compute_features(mask):
    """Compute the 16 features from a 0/255 mask of one bean. Returns a dict in FEATURE_NAMES order."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)

    area = float(np.count_nonzero(mask))                    # pixels inside the bean
    perimeter = outline_length(contour)                     # length of the outline

    # Major and minor axis: the ellipse that has the same second moments as the bean.
    # For a filled ellipse the variance along an axis is (axis_length / 4) squared.
    m = cv2.moments(mask, binaryImage=True)
    cxx, cyy, cxy = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    common = np.sqrt(((cxx - cyy) / 2) ** 2 + cxy ** 2)
    major = 4 * np.sqrt((cxx + cyy) / 2 + common)
    minor = 4 * np.sqrt(max((cxx + cyy) / 2 - common, 1e-9))

    # ConvexArea: pixels inside the convex hull of the bean.
    hull = cv2.convexHull(contour)
    hull_mask = np.zeros_like(mask)
    cv2.fillPoly(hull_mask, [hull], 255)
    convex_area = float(np.count_nonzero(hull_mask))

    # Extent: bean area divided by the area of its (axis-aligned) bounding box.
    _, _, bw, bh = cv2.boundingRect(contour)
    equiv_diameter = np.sqrt(4 * area / np.pi)

    values = [
        area,
        perimeter,
        major,
        minor,
        major / minor,                                       # AspectRation
        np.sqrt(1 - (minor / major) ** 2),                   # Eccentricity
        convex_area,
        equiv_diameter,
        area / (bw * bh),                                    # Extent
        area / convex_area,                                  # Solidity
        4 * np.pi * area / perimeter ** 2,                   # roundness
        equiv_diameter / major,                              # Compactness
        major / area,                                        # ShapeFactor1
        area / major ** 3,                                   # ShapeFactor2 (what the dataset uses)
        area / ((major / 2) ** 2 * np.pi),                   # ShapeFactor3
        area / ((major / 2) * (minor / 2) * np.pi),          # ShapeFactor4
    ]
    return dict(zip(FEATURE_NAMES, map(float, values)))


def extract_features(image_bgr, calibrate=True):
    """Photo -> (features dict, mask used for measuring, scale factor).

    calibrate=False measures the bean at the photo's own pixel scale. It is only there
    to show why calibration is needed.
    """
    mask = segment_bean(image_bgr)
    factor = 1.0
    if calibrate:
        mask, factor = calibrate_mask(mask)
    return compute_features(mask), mask, factor
