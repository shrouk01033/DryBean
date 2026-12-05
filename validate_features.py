"""Checks for the feature extraction. Run:  python validate_features.py"""
import cv2
import numpy as np
import pandas as pd

from bean_features import FEATURE_NAMES, TARGET_AREA, extract_features
from make_test_image import make_bean_photo

data = pd.read_excel("Dry_Bean_Dataset.xlsx").drop_duplicates()
ranges = data[FEATURE_NAMES].agg(["min", "mean", "max"]).T

# 1. The formulas reproduce the dataset columns exactly from Area, Perimeter and the axes.
A, P, L, l = data.Area, data.Perimeter, data.MajorAxisLength, data.MinorAxisLength
formulas = {
    "AspectRation": L / l, "Eccentricity": np.sqrt(1 - (l / L) ** 2),
    "EquivDiameter": np.sqrt(4 * A / np.pi), "Solidity": A / data.ConvexArea,
    "roundness": 4 * np.pi * A / P ** 2, "Compactness": np.sqrt(4 * A / np.pi) / L,
    "ShapeFactor1": L / A, "ShapeFactor2": A / L ** 3,
    "ShapeFactor3": A / ((L / 2) ** 2 * np.pi), "ShapeFactor4": A / ((L / 2) * (l / 2) * np.pi),
}
print("1. Max relative error of each formula against the dataset column")
for name, value in formulas.items():
    print("   %-14s %.2e" % (name, (np.abs(value - data[name]) / data[name]).max()))
print("   (ShapeFactor2 as l/A instead: %.2f relative error)" % (np.abs(l / A - data.ShapeFactor2) / data.ShapeFactor2).max())

# 2. The calibration target is the dataset median Area.
print("\n2. Dataset median Area = %.0f, TARGET_AREA = %.0f" % (data.Area.median(), TARGET_AREA))
assert data.Area.median() == TARGET_AREA

# 3. The same bean photographed at 3 sizes, with and without calibration.
print("\n3. Same synthetic bean at 3 photo sizes")
rows = {}
for label, size, frac in [("small photo (600 px)", 600, 0.20), ("normal (1200 px)", 1200, 0.38), ("large (3000 px)", 3000, 0.38)]:
    photo = make_bean_photo(size=size, bean_len=size * frac)
    for cal in (True, False):
        feats, _, _ = extract_features(photo, calibrate=cal)
        rows[(label, "calibrated" if cal else "raw pixels")] = feats
table = pd.DataFrame(rows).T
outside = {k: [n for n in FEATURE_NAMES if not ranges.loc[n, "min"] <= v[n] <= ranges.loc[n, "max"]] for k, v in rows.items()}
for k, v in outside.items():
    print("   %-22s %-11s outside dataset range: %s" % (k[0], k[1], v or "none"))

# 4. Calibrated features of the normal photo against min / mean / max of the dataset.
print("\n4. Extracted vs dataset (normal photo, calibrated)")
feats = rows[("normal (1200 px)", "calibrated")]
out = pd.DataFrame({"extracted": pd.Series(feats), "min": ranges["min"], "mean": ranges["mean"], "max": ranges["max"]})
out["in range"] = (out.extracted >= out["min"]) & (out.extracted <= out["max"])
print(out.round(4).to_string())
out.round(5).to_csv("feature_check.csv")
