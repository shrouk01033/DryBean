"""Make a synthetic photo of one bean on white paper (for testing only, not a real photo)."""
import sys
import cv2
import numpy as np


def make_bean_photo(size=1200, bean_len=None, aspect=1.5, angle=25, seed=3, path=None):
    """A kidney-ish bean shape with a bumpy edge, soft shadow, texture, noise and blur."""
    rng = np.random.default_rng(seed)
    bean_len = bean_len or size * 0.38
    img = np.full((size, size, 3), (238, 240, 242), np.uint8)
    # vignette, like uneven room light
    yy, xx = np.mgrid[0:size, 0:size]
    img = (img * (1 - 0.10 * (((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size / 1.4) ** 2))[..., None]).astype(np.uint8)
    # bean outline: ellipse radius with a few smooth bumps
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    a, b = bean_len / 2, bean_len / 2 / aspect
    bump = 1 + 0.015 * np.sin(3 * t + 1) + 0.010 * np.sin(5 * t + 2) + 0.004 * rng.standard_normal(720).cumsum() / 10
    x, y = a * np.cos(t) * bump, b * np.sin(t) * bump
    x = x - 0.04 * a * np.cos(t - 1.3) ** 2          # slight dent on one side
    ca, sa = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    pts = np.stack([size / 2 + x * ca - y * sa, size / 2 + x * sa + y * ca], 1)
    shadow = np.zeros((size, size), np.uint8)
    cv2.fillPoly(shadow, [(pts + size * 0.006).astype(np.int32)], 255)
    shadow = cv2.GaussianBlur(shadow, (0, 0), size * 0.006)
    img = (img * (1 - 0.18 * shadow[..., None] / 255.0)).astype(np.uint8)
    body = np.zeros((size, size), np.uint8)
    cv2.fillPoly(body, [pts.astype(np.int32)], 255)
    # bean colour (brown) with texture and a highlight
    tex = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), 3) * 18
    colour = np.array([60, 95, 150], np.float32)       # BGR brown
    bean = np.clip(colour + tex[..., None], 0, 255)
    hl = cv2.GaussianBlur(body, (0, 0), size * 0.03).astype(np.float32) / 255.0
    bean = np.clip(bean + 40 * hl[..., None] * (yy < size / 2)[..., None], 0, 255)
    soft = cv2.GaussianBlur(body, (0, 0), 1.2).astype(np.float32)[..., None] / 255.0
    img = (img * (1 - soft) + bean * soft).astype(np.uint8)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    if path:
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return img


if __name__ == "__main__":
    make_bean_photo(path=sys.argv[1] if len(sys.argv) > 1 else "test_bean.jpg")
