"""makes the page flat and even before the small reader sees it"""

import cv2
import numpy as np

SEARCH_SIDE = 800
SMALLEST_SHARE, LARGEST_SHARE = 0.2, 0.97
CORNER_SHARE = 0.03
CUT_SHARE = 0.012
WHITE_BORDER = 30
WHITE = 255


def _corners(gray: np.ndarray) -> np.ndarray | None:
    """the four corners of the bright sheet or none when there is no clear one"""
    scale = SEARCH_SIDE / max(gray.shape)
    small = cv2.GaussianBlur(cv2.resize(gray, None, fx=scale, fy=scale), (0, 0), 4)
    _, mask = cv2.threshold(small, 0, WHITE, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not shapes:
        return None

    sheet = max(shapes, key=cv2.contourArea)
    if not SMALLEST_SHARE < cv2.contourArea(sheet) / mask.size < LARGEST_SHARE:
        return None

    edge = CORNER_SHARE * cv2.arcLength(sheet, True)
    found = cv2.approxPolyDP(cv2.convexHull(sheet), edge, True).reshape(-1, 2)

    return found.astype(np.float32) / scale if len(found) == 4 else None


def _straight(gray: np.ndarray, found: np.ndarray) -> np.ndarray:
    total, gap = found.sum(1), found[:, 0] - found[:, 1]
    order = [total.argmin(), gap.argmax(), total.argmax(), gap.argmin()]
    a, b, c, d = found[order]
    width = int(max(np.linalg.norm(a - b), np.linalg.norm(d - c)))
    height = int(max(np.linalg.norm(a - d), np.linalg.norm(b - c)))
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    move = cv2.getPerspectiveTransform(found[order], target)
    page = cv2.warpPerspective(gray, move, (width, height), flags=cv2.INTER_CUBIC)
    cut = int(CUT_SHARE * max(width, height))

    return page[cut : height - cut, cut : width - cut]


def _even_light(gray: np.ndarray) -> np.ndarray:
    small = cv2.dilate(cv2.resize(gray, None, fx=0.25, fy=0.25), np.ones((9, 9), np.uint8))
    paper = cv2.resize(cv2.medianBlur(small, 31), gray.shape[::-1])

    return cv2.divide(gray, paper, scale=WHITE)


def clean_page(image: bytes) -> bytes:
    gray = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_GRAYSCALE)
    found = _corners(gray)
    page = _even_light(gray if found is None else _straight(gray, found))
    border = [WHITE_BORDER] * 4
    page = cv2.copyMakeBorder(page, *border, cv2.BORDER_CONSTANT, value=WHITE)

    return cv2.imencode(".png", page)[1].tobytes()
