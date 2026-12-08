"""Stage 0: put documents in a standard position.

* ``rectify``: find the card outline (largest 4-corner contour) and warp it flat. Useful for
  camera captures; scans that already fill the frame are returned unchanged.
* ``register``: ORB keypoints + RANSAC homography onto a reference image of the same type.
  Used to build clean per-type templates for the template-difference view.
"""
from __future__ import annotations

import cv2
import numpy as np


def _order(pts: np.ndarray) -> np.ndarray:
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def rectify(img: np.ndarray, min_area: float = 0.4, out_size: tuple[int, int] | None = None) -> tuple[np.ndarray, bool]:
    """Return (image, changed). ``out_size`` = (w, h) of the flattened card (e.g. the template size)."""
    h, w = img.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.contourArea(approx) > min_area * h * w:
            best = approx.reshape(4, 2).astype(np.float32)
            break
    if best is None:
        return img, False
    src = _order(best)
    if out_size is None:
        ow = int(max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3])))
        oh = int(max(np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1])))
    else:
        ow, oh = out_size
    if ow > 0.97 * w and oh > 0.97 * h:  # already flat and full-frame
        return img, False
    dst = np.float32([[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (ow, oh), borderMode=cv2.BORDER_REPLICATE), True


def register(img: np.ndarray, ref: np.ndarray, n_features: int = 3000, min_inliers: int = 25) -> tuple[np.ndarray, bool]:
    """Warp ``img`` onto ``ref`` (same document type). Returns (warped, ok)."""
    orb = cv2.ORB_create(n_features)
    g1, g2 = (cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in (img, ref))
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        return img, False
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < min_inliers:
        return img, False
    p1 = np.float32([k1[m.queryIdx].pt for m in matches])
    p2 = np.float32([k2[m.trainIdx].pt for m in matches])
    H, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
    if H is None or inl.sum() < min_inliers:
        return img, False
    return cv2.warpPerspective(img, H, (ref.shape[1], ref.shape[0]), borderMode=cv2.BORDER_REPLICATE), True
