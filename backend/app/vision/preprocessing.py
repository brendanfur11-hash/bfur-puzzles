"""Image decoding and preprocessing helpers for MeowDoku puzzles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

Image: TypeAlias = NDArray[np.uint8]
Point: TypeAlias = NDArray[np.float32]


@dataclass(frozen=True)
class PreprocessingResult:
    """Processed image stages and possible puzzle-grid candidates."""

    original: Image
    grayscale: Image
    threshold: Image
    edges: Image
    contours: tuple[NDArray[np.int32], ...]
    grid_candidates: tuple[Point, ...]
    corrected: Image | None
    debug_images: dict[str, Image]


def decode_uploaded_image(uploaded_image: bytes | bytearray | memoryview | BinaryIO) -> Image:
    """Decode uploaded image bytes into OpenCV's three-channel BGR format.

    OpenCV's ``imdecode`` reads encoded formats such as JPEG and PNG directly
    from a NumPy byte buffer. It returns ``None`` for data it cannot decode.
    """
    if hasattr(uploaded_image, "read"):
        encoded = uploaded_image.read()
    else:
        encoded = uploaded_image

    if not isinstance(encoded, (bytes, bytearray, memoryview)) or not encoded:
        raise ValueError("Uploaded image must contain encoded image bytes.")

    byte_array = np.frombuffer(encoded, dtype=np.uint8)
    image = cv2.imdecode(byte_array, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("Uploaded data is not a decodable image.")
    return image


def convert_to_grayscale(image: Image) -> Image:
    """Convert a BGR image to one intensity channel using OpenCV."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def blur_grayscale(grayscale: Image) -> Image:
    """Apply a 5x5 Gaussian blur to reduce small texture and sensor noise."""
    if grayscale.ndim != 2 or grayscale.size == 0:
        raise ValueError("Expected a non-empty grayscale image.")
    return cv2.GaussianBlur(grayscale, (5, 5), 0)


def threshold_grayscale(
    grayscale: Image, *, block_size: int = 31, constant: float = 7
) -> Image:
    """Smooth small image noise and adaptively binarize unevenly lit photos.

    Gaussian blur suppresses texture before thresholding. Adaptive Gaussian
    thresholding computes a local threshold for each neighborhood rather than
    relying on one brightness cutoff across the entire photograph.
    """
    if grayscale.ndim != 2 or grayscale.size == 0:
        raise ValueError("Expected a non-empty grayscale image.")
    if not isinstance(block_size, int) or isinstance(block_size, bool):
        raise ValueError("Threshold block_size must be an odd integer of at least 3.")
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("Threshold block_size must be an odd integer of at least 3.")

    blurred = blur_grayscale(grayscale)
    return _adaptive_threshold(blurred, block_size=block_size, constant=constant)


def _adaptive_threshold(
    blurred: Image, *, block_size: int, constant: float
) -> Image:
    return cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        constant,
    )


def detect_grid_contours(
    edges: Image,
    image_shape: tuple[int, ...],
    *,
    min_area_ratio: float = 0.1,
) -> tuple[tuple[NDArray[np.int32], ...], tuple[Point, ...], Image]:
    """Find contours and retain convex quadrilaterals as grid candidates.

    A morphological close joins small gaps in the Canny edge map. Contour
    approximation reduces each outline to a small polygon; large convex,
    roughly square four-corner polygons are plausible board boundaries.
    """
    if edges.ndim != 2 or edges.size == 0:
        raise ValueError("Expected a non-empty single-channel edge image.")
    if len(image_shape) < 2 or image_shape[0] <= 0 or image_shape[1] <= 0:
        raise ValueError("Image shape must include positive height and width.")
    if not 0 < min_area_ratio <= 1:
        raise ValueError("min_area_ratio must be greater than 0 and at most 1.")

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    found_contours, _ = cv2.findContours(
        closed_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = tuple(found_contours)
    min_area = image_shape[0] * image_shape[1] * min_area_ratio
    candidates: list[tuple[float, Point]] = []

    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0 or cv2.contourArea(contour) < min_area:
            continue
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            corners = order_corners(polygon.reshape(4, 2))
            top_left, top_right, bottom_right, bottom_left = corners
            candidate_width = (
                np.linalg.norm(top_right - top_left)
                + np.linalg.norm(bottom_right - bottom_left)
            ) / 2
            candidate_height = (
                np.linalg.norm(bottom_left - top_left)
                + np.linalg.norm(bottom_right - top_right)
            ) / 2
            aspect_ratio = candidate_width / candidate_height
            if 0.45 <= aspect_ratio <= 2.2:
                square_likeness = min(aspect_ratio, 1 / aspect_ratio)
                board_score = float(cv2.contourArea(polygon)) * square_likeness
                candidates.append((board_score, corners))
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    ordered_candidates = tuple(corners for _, corners in candidates)

    contour_image = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_image, contours, -1, (0, 180, 0), 2)
    if ordered_candidates:
        cv2.polylines(
            contour_image,
            [ordered_candidates[0].astype(np.int32)],
            True,
            (0, 0, 255),
            3,
        )
    return contours, ordered_candidates, contour_image


def detect_colored_board(image: Image, *, min_area_ratio: float = 0.05) -> Point | None:
    """Find a square board made of saturated tiles with light gutters.

    Closing small gaps in the saturation mask joins adjacent colored cells
    while leaving distant interface elements disconnected. The largest
    sufficiently large, near-square component is returned as an axis-aligned
    candidate; this fallback is intended for flat screenshots, not perspective
    photographs.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Expected a non-empty three-channel BGR image.")
    if not 0 < min_area_ratio <= 1:
        raise ValueError("min_area_ratio must be greater than 0 and at most 1.")

    height, width = image.shape[:2]
    kernel_size = max(3, int(round(min(height, width) * 0.014)) | 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_size, kernel_size)
    )
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturated = cv2.inRange(
        hsv,
        np.array([0, 55, 55], dtype=np.uint8),
        np.array([179, 255, 255], dtype=np.uint8),
    )
    closed = cv2.morphologyEx(saturated, cv2.MORPH_CLOSE, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    minimum_area = height * width * min_area_ratio
    candidates: list[tuple[int, int, int, int, int]] = []

    for x, y, box_width, box_height, area in stats[1:count]:
        aspect_ratio = box_width / box_height
        if (
            area >= minimum_area
            and 0.75 <= aspect_ratio <= 1.25
        ):
            candidates.append(
                (int(area), int(x), int(y), int(box_width), int(box_height))
            )

    if not candidates:
        return None

    _, x, y, box_width, box_height = max(candidates)
    return np.array(
        [
            [x, y],
            [x + box_width - 1, y],
            [x + box_width - 1, y + box_height - 1],
            [x, y + box_height - 1],
        ],
        dtype=np.float32,
    )


def order_corners(points: NDArray[np.generic]) -> Point:
    """Arrange four corners clockwise, starting with the visually top-left."""
    if points.shape != (4, 2):
        raise ValueError("Expected exactly four two-dimensional corner points.")

    corners = points.astype(np.float32)
    center = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
    ordered = corners[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0)


def correct_perspective(image: Image, corners: Point) -> Image:
    """Warp a four-cornered board to a top-down rectangular view.

    ``getPerspectiveTransform`` computes the projective mapping; ``warpPerspective``
    resamples the source pixels into that rectangle.
    """
    if corners.shape != (4, 2):
        raise ValueError("Expected exactly four two-dimensional corner points.")

    top_left, top_right, bottom_right, bottom_left = corners
    width = max(
        np.linalg.norm(top_right - top_left),
        np.linalg.norm(bottom_right - bottom_left),
    )
    height = max(
        np.linalg.norm(bottom_left - top_left),
        np.linalg.norm(bottom_right - top_right),
    )
    output_width, output_height = int(round(width)), int(round(height))
    if output_width < 1 or output_height < 1:
        raise ValueError("Corner points must enclose a non-zero area.")

    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(corners.astype(np.float32), destination)
    return cv2.warpPerspective(image, transform, (output_width, output_height))


def preprocess_image(
    uploaded_image: bytes | bytearray | memoryview | BinaryIO,
    *,
    threshold_block_size: int = 31,
    threshold_constant: float = 7,
    canny_thresholds: tuple[int, int] = (50, 150),
    min_grid_area_ratio: float = 0.1,
) -> PreprocessingResult:
    """Decode and preprocess an upload, retaining images for visual debugging.

    Quadrilateral edge detection handles photographed boards. If it finds no
    candidate, a saturated-tile fallback supports flat screenshots with
    rounded cells and light gutters.
    """
    if (
        len(canny_thresholds) != 2
        or canny_thresholds[0] < 0
        or canny_thresholds[1] <= canny_thresholds[0]
    ):
        raise ValueError("Canny thresholds must be two increasing non-negative values.")

    original = decode_uploaded_image(uploaded_image)
    grayscale = convert_to_grayscale(original)
    if not isinstance(threshold_block_size, int) or isinstance(threshold_block_size, bool):
        raise ValueError("Threshold block_size must be an odd integer of at least 3.")
    if threshold_block_size < 3 or threshold_block_size % 2 == 0:
        raise ValueError("Threshold block_size must be an odd integer of at least 3.")
    blurred = blur_grayscale(grayscale)
    threshold = _adaptive_threshold(
        blurred, block_size=threshold_block_size, constant=threshold_constant
    )

    # Canny marks strong intensity transitions; the close operation in contour
    # detection below reconnects short breaks along those edges.
    edges = cv2.Canny(grayscale, canny_thresholds[0], canny_thresholds[1])
    contours, candidates, contour_image = detect_grid_contours(
        edges, original.shape, min_area_ratio=min_grid_area_ratio
    )
    if not candidates:
        colored_board = detect_colored_board(original)
        if colored_board is not None:
            candidates = (colored_board,)
            cv2.polylines(
                contour_image,
                [colored_board.astype(np.int32)],
                True,
                (0, 0, 255),
                3,
            )
    corrected = (
        correct_perspective(original, candidates[0]) if candidates else None
    )

    debug_images = {
        "original": original.copy(),
        "grayscale": grayscale,
        "blurred": blurred,
        "threshold": threshold,
        "edges": edges,
        "contours": contour_image,
    }
    if corrected is not None:
        debug_images["perspective_corrected"] = corrected

    return PreprocessingResult(
        original=original,
        grayscale=grayscale,
        threshold=threshold,
        edges=edges,
        contours=contours,
        grid_candidates=candidates,
        corrected=corrected,
        debug_images=debug_images,
    )
