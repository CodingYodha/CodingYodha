"""Splits the elephant painting into a still background, the flag and separate clouds, so each can move."""
import cv2
import numpy as np

# Outline of the big flag, in painting pixels (the painting is 1080 x 1080). The pole stays with the background.
FLAG = [(626, 130), (650, 133), (690, 154), (740, 183), (770, 199), (800, 218), (822, 233), (860, 235), (900, 244),
        (945, 251), (990, 255), (1025, 270), (1050, 295), (1080, 310), (1080, 346), (1055, 335), (1035, 330), (1066, 346),
        (1066, 362), (1040, 362), (1020, 356), (985, 345), (1012, 366), (1021, 390), (996, 390), (965, 372), (940, 352),
        (900, 331), (860, 336), (820, 321), (790, 301), (765, 281), (740, 266), (700, 261), (660, 261), (626, 259)]


def load(path):
    return cv2.imread(path, cv2.IMREAD_COLOR)


def flag_mask(img):
    h, w = img.shape[:2]
    poly = np.zeros((h, w), np.uint8)
    cv2.fillPoly(poly, [np.array(FLAG, np.int32)], 255)
    near = cv2.dilate(poly, np.ones((9, 9), np.uint8))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue, sat, val = [hsv[..., i].astype(int) for i in range(3)]
    b, g, r = [img[..., i].astype(int) for i in range(3)]
    crimson = ((hue <= 6) | (hue >= 170)) & (sat > 150) & (val < 200)
    mask = np.where(near > 0, cv2.GC_PR_BGD, cv2.GC_BGD).astype(np.uint8)
    mask[poly > 0] = cv2.GC_PR_FGD
    mask[(poly > 0) & crimson] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.setRNGSeed(1)
    cv2.grabCut(img, mask, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
    out = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255
    out[:, :626] = 0
    out[(sat < 130) & (val > 150)] = 0          # parchment showing between the tails
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out)
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 250]
    return np.isin(lab, big).astype(np.uint8) * 255


def cloud_masks(img, flag):
    """Every navy swirl cloud in the sky, one mask each (cream outline included)."""
    b, g, r = [img[..., i].astype(int) for i in range(3)]
    navy = ((b - r > 12) & (b < 170)).astype(np.uint8) * 255
    navy[640:, :] = 0          # sky only
    navy[560:, :900] = 0
    navy[:, :560] = 0
    navy[150:560, 560:800] = 0  # riders and howdah
    navy[300:560, 800:900] = 0
    navy[flag > 0] = 0
    navy = cv2.morphologyEx(navy, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    joined = cv2.morphologyEx(navy, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 2500:
            continue
        m = (lab == i).astype(np.uint8) * 255
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(m, cnt, -1, 255, -1)                                        # fill the cream swirls inside
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))     # and the cream edge around
        m[cv2.dilate(flag, np.ones((7, 7), np.uint8)) > 0] = 0
        out.append(m)
    return out


def fit_sun(img):
    """Centre and radius of the red disc, fitted to the parts of its edge that nothing covers."""
    b, g, r = [img[..., i].astype(int) for i in range(3)]
    red = cv2.morphologyEx(((r > 150) & (g < 115) & (b < 80)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    pts = [(x, 100 + np.argmax(red[100:300, x])) for x in range(470, 612, 3) if red[100:300, x].any()]
    pts += [(820 - np.argmax(red[y, 700:820][::-1]), y) for y in range(268, 372, 3) if red[y, 700:820].any()]
    pts = np.array(pts, float)
    keep = np.ones(len(pts), bool)
    for _ in range(6):
        x, y = pts[keep, 0], pts[keep, 1]
        a, b_, c = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(x))], x * x + y * y, rcond=None)[0]
        rad = np.sqrt(c + a * a + b_ * b_)
        err = np.abs(np.hypot(pts[:, 0] - a, pts[:, 1] - b_) - rad)
        keep = err < max(3, np.percentile(err, 70))
    return a, b_, rad


def tile(patch, shape):
    """Repeat a patch mirrored, so it has no visible seams."""
    pair = np.hstack([patch, patch[:, ::-1]])
    quad = np.vstack([pair, pair[::-1]])
    reps = (shape[0] // quad.shape[0] + 1, shape[1] // quad.shape[1] + 1, 1)
    return np.tile(quad, reps)[:shape[0], :shape[1]]


def background(img, flag, clouds):
    """The painting with the moving parts painted over, so nothing doubles when they shift."""
    holes = cv2.dilate(flag, np.ones((7, 7), np.uint8))
    for m in clouds:
        holes = cv2.bitwise_or(holes, m)
    cx, cy, rad = fit_sun(img)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    disc = np.clip(rad - np.hypot(xx - cx, yy - cy) + .5, 0, 1)[..., None]
    paper = tile(img[30:110, 440:540], img.shape).astype(float)   # clean parchment, top left
    sun = tile(img[180:240, 545:600], img.shape).astype(float)    # clean red, left of the pole
    fill = paper * (1 - disc) + sun * disc
    # match the fill to the shade of its surroundings
    known = ((holes == 0).astype(np.float32))[..., None]
    diff = (img.astype(float) - fill) * known
    diff[np.abs(diff).sum(axis=2) > 60] = 0
    known[np.abs(img.astype(float) - fill).sum(axis=2) > 60] = 0
    shade = cv2.GaussianBlur(diff.astype(np.float32), (0, 0), 14) / (cv2.GaussianBlur(known.astype(np.float32), (0, 0), 14)[..., None] + 1e-3)
    soft = cv2.GaussianBlur(holes, (5, 5), 0)[..., None] / 255.0
    out = img * (1 - soft) + np.clip(fill + shade, 0, 255) * soft
    return out.astype(np.uint8)
