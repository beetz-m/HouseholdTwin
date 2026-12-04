"""Size of an avocado from an image, relative to an object the robot knows the size of (the cutting board of the counter
scene; any object with known dimensions works the same way), with or without the camera's parameters.

What is measured: the fruit's DIAMETER D. A fruit lying on its side on the board shows its full diameter across its
long axis from any viewing direction; its length is foreshortened by an unknown yaw and is not estimated here (the
belief keeps the length from its prior and the aspect ratio the photo gives, food/avocado_vision.py).

Four cases, by what the robot knows (each returns D in mm with a standard deviation from Monte Carlo over the stated
noise, and the assumptions it rests on):

  A  intrinsics K and depth      the fruit's distance is measured: D = D_px Z / f (Z of the fruit's axis = the median
                                 surface depth + D/2, solved by fixed point)
  B  intrinsics K, no depth      the board's four corners and its known size give the board plane (homography ->
                                 pose); the fruit lies on the board, so its axis is at height D/2 above the plane on
                                 the ray through its centroid: solve D = D_px Z(D) / f
  C  no intrinsics               as B, with the focal length estimated from the same homography (one plane gives f
                                 under the usual assumptions: square pixels, principal point at the image centre)
  D  only a reference length     mm per pixel from the board's front and back edges (the edges across the view,
                                 not foreshortened by the camera's elevation), times the fruit's pixel diameter; the
                                 fruit's depth relative to the edges' is unknown (DEPTH_RATIO_SD)

Noise model (ILLUSTRATIVE, stated so the uncertainty is controllable): CORNER_SD pixels on each board corner, WIDTH_SD
pixels on the fruit's measured width (silhouette edge), DEPTH_SD metres of depth noise (case A), DEPTH_RATIO_SD for
case D. The method does not detect the board or segment the fruit; it takes the corners and the fruit's silhouette
measurements as inputs (food/avocado_vision.py segments the fruit; the board's corners come from its model in the
scene and a corner detector, not part of this module).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

CORNER_SD = 1.5          # px
WIDTH_SD = 1.5           # px: an exact silhouette
WIDTH_SD_SEGMENTED = 2.5 # px: segment_on_board's silhouette (edge noise and the contact shadow; set from the Isaac
#                          render test of 2026-12-04 at 1.5 px -> 0.83 coverage, checked on a fresh set of views)
DEPTH_SD = 0.004         # m (an RGB-D camera at ~1 m)
DEPTH_RATIO_SD = 0.06    # case D: the fruit's depth over the board edges' mean depth, relative sd
DEPTH_RATIO_MEAN = 0.975  # case D: the fruit lies ON the board, its centre D/2 higher and so nearer the camera than the
#                           edges: (1 + (D/2) sin(elevation) / distance)^-1 over the head camera's range (elevation
#                           35-70 deg, 0.6-1.2 m; DERIVED, an assumption about where the robot looks from)
N_MC = 300

REFERENCES = {
    # name: (kind, dimensions in m, source)
    "cutting_board": ("rectangle", (0.32, 0.48), "cram/scene_templates.py CT1 board size (DESIGN)"),
}


@dataclass
class SizeEstimate:
    D_mm: float
    sd_mm: float
    case: str
    assumptions: list = field(default_factory=list)
    f_px: float | None = None


# ------------------------------------------------------------------------------------------ silhouette measurement
def min_caliper_width(mask):
    """The silhouette's minimum caliper (Feret) width, px: rotating calipers over its convex hull. For an elongated,
    roughly round fruit this is its largest cross-section diameter seen from any direction (one cross-section diameter
    is always perpendicular to the line of sight), unlike the width across the image's major axis, which turns into
    the foreshortened length when the fruit points at the camera."""
    import cv2
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.vstack([c.reshape(-1, 2) for c in cnts]).astype(float)
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(float)
    best = np.inf
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        e = b - a
        n = np.linalg.norm(e)
        if n < 1e-9:
            continue
        nrm = np.array([-e[1], e[0]]) / n
        best = min(best, float(np.max((hull - a) @ nrm)))
    return best                                            # filled masks already include their boundary pixels


def segment_on_board(bgr, roi=None):
    """The fruit's silhouette on the light board: Otsu's threshold on CIELAB lightness (a Hass skin is dark at every
    ripeness stage, L* 40 -> 27, the board light), the largest dark component (inside `roi` = x, y, w, h if given),
    holes filled. Assumes a dark fruit on a light, plain board; food/avocado_vision.segment is for close-up photos of
    one fruit and takes the whole board here (2026-12-04 render test)."""
    import cv2
    img = bgr if roi is None else bgr[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]]
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    t, _ = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (L < t).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    if n < 2:
        raise ValueError("no dark region")
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == big).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
    out = np.zeros(bgr.shape[:2], bool)
    if roi is None:
        out[:] = filled.astype(bool)
    else:
        out[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]] = filled.astype(bool)
    return out


# ----------------------------------------------------------------------------------------------- plane geometry
def homography(world_xy, img_uv):
    """DLT homography mapping plane points (x, y) to pixels (u, v)."""
    A = []
    for (x, y), (u, v) in zip(world_xy, img_uv):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, Vt = np.linalg.svd(np.asarray(A, float))
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def focal_from_homography(H, cx, cy):
    """f from one plane (square pixels, principal point (cx, cy)): r1 . r2 = 0 and |r1| = |r2| for r = K^-1 h."""
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    G = T @ H
    h1, h2 = G[:, 0], G[:, 1]
    # with K' = diag(f, f, 1): r1.r2 = (h1x h2x + h1y h2y) / f^2 + h1z h2z = 0
    #                          |r1|^2 - |r2|^2 = (h1x^2 + h1y^2 - h2x^2 - h2y^2) / f^2 + h1z^2 - h2z^2 = 0
    a = np.array([h1[0] * h2[0] + h1[1] * h2[1], h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2])
    b = -np.array([h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2])
    w = float(a @ b / (a @ a))                             # w = 1 / f^2 (least squares over both equations)
    if w <= 0:
        raise ValueError("focal length not observable from this view (the board is seen nearly frontally)")
    return 1.0 / math.sqrt(w)


def plane_pose(H, K):
    """Rotation R and translation t of the board plane in the camera frame (z = 0 of the board is the plane)."""
    M = np.linalg.inv(K) @ H
    lam = 1.0 / np.linalg.norm(M[:, 0])
    r1, r2, t = M[:, 0] * lam, M[:, 1] * lam, M[:, 2] * lam
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt, t


def board_corners(size):
    a, b = size[0] / 2, size[1] / 2
    return np.array([[-a, -b], [a, -b], [a, b], [-a, b]])


# --------------------------------------------------------------------------------------------- the four cases
def _d_on_plane(centroid_uv, width_px, K, R, t, iters=6):
    """Fixed point: the fruit's axis is at height D/2 on the ray through its centroid; D = width_px Z / f."""
    n = R[:, 2]                                            # plane normal (camera frame), the board's up
    if n @ (-t) < 0:                                       # the normal towards the camera
        n = -n
    ray = np.linalg.inv(K) @ np.array([centroid_uv[0], centroid_uv[1], 1.0])
    f = K[0, 0]
    D = 0.066
    for _ in range(iters):
        # point X = s ray with n . (X - t) = D/2
        s = (D / 2 + n @ t) / (n @ ray)
        Z = s * ray[2]
        D = width_px * Z / f
    return D


def estimate(case, *, width_px, centroid_uv, corners_uv=None, K=None, image_size=None, depth_m=None,
             edge_px=None, reference="cutting_board", rng=None, n=N_MC, width_sd=None):
    """D of the fruit with its uncertainty, by Monte Carlo over the stated noise.

    width_px     the fruit's maximum width across its long axis in the image (silhouette), px
    centroid_uv  the fruit silhouette's centroid, px
    corners_uv   the board's four corners in the order of board_corners (cases B, C)
    K            3x3 intrinsics (cases A, B); image_size (w, h) for case C's principal point
    depth_m      the median depth of the fruit's visible surface (case A)
    edge_px      the board's front and back edge lengths in pixels (case D)"""
    rng = rng or np.random.default_rng(0)
    kind, size, src = REFERENCES[reference]
    out, f_used = [], []
    for _ in range(n):
        w = width_px + rng.normal(0, WIDTH_SD if width_sd is None else width_sd)
        if case == "A":
            z_s = depth_m + rng.normal(0, DEPTH_SD)
            D = 0.066
            for _ in range(6):
                D = w * (z_s + D / 2) / K[0, 0]
            out.append(D)
            continue
        if case == "D":
            e = np.asarray(edge_px, float) + rng.normal(0, CORNER_SD * math.sqrt(2), 2)
            mm_per_px = size[1] / e.mean()
            out.append(w * mm_per_px * (DEPTH_RATIO_MEAN + rng.normal(0, DEPTH_RATIO_SD)))
            continue
        c = np.asarray(corners_uv, float) + rng.normal(0, CORNER_SD, (4, 2))
        H = homography(board_corners(size), c)
        if case == "B":
            Kc = K
        else:
            cx, cy = image_size[0] / 2, image_size[1] / 2
            try:
                f = focal_from_homography(H, cx, cy)
            except ValueError:
                continue
            f_used.append(f)
            Kc = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        R, t = plane_pose(H, Kc)
        out.append(_d_on_plane(centroid_uv, w, Kc, R, t))
    out = np.asarray(out)
    assume = {"A": ["intrinsics known", "depth of the fruit's visible surface measured"],
              "B": ["intrinsics known", "the fruit lies on the board", f"board {size[0]} x {size[1]} m ({src})"],
              "C": ["square pixels, principal point at the image centre", "the fruit lies on the board",
                    f"board {size[0]} x {size[1]} m ({src})"],
              "D": ["the board's front and back edges are across the view",
                    f"the fruit's depth equals the edges' mean depth +- {DEPTH_RATIO_SD:.0%}",
                    f"board width {size[1]} m ({src})"]}[case]
    if not len(out):
        raise ValueError("no estimate (the view does not determine the focal length)")
    return SizeEstimate(float(np.mean(out) * 1e3), float(np.std(out) * 1e3), case, assume,
                        float(np.mean(f_used)) if f_used else None)
