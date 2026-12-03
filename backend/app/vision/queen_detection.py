"""Template-based recognition of pre-placed LinkedIn Queens markers.

Queens templates must be cropped from representative Queens screenshots. The
correlation scores are similarity values, not calibrated probabilities, so
ambiguous cells are deliberately returned for manual review.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

Image: TypeAlias = NDArray[np.uint8]
Coordinate: TypeAlias = tuple[int, int]
QueenCellStatus: TypeAlias = Literal["queen", "empty", "uncertain"]


@dataclass(frozen=True)
class QueenCellPrediction:
    coordinate: Coordinate
    status: QueenCellStatus
    confidence: float


@dataclass(frozen=True)
class QueenDetectionResult:
    queen_coordinates: list[Coordinate]
    confidence_scores: dict[Coordinate, float]
    cell_scores: dict[Coordinate, float]
    uncertain_cells: list[Coordinate]
    predictions: tuple[QueenCellPrediction, ...]
    debug_image: Image


def normalize_queen_cell(
    cell_image: Image, *, size: int = 64, crop_margin: float = 0.08
) -> Image:
    """Normalize the foreground silhouette in a cell for template comparison."""
    if (
        cell_image.ndim != 3
        or cell_image.shape[2] != 3
        or cell_image.dtype != np.uint8
        or cell_image.size == 0
    ):
        raise ValueError("Expected a non-empty three-channel uint8 BGR cell image.")
    if not isinstance(size, int) or isinstance(size, bool) or size < 16:
        raise ValueError("Normalization size must be an integer of at least 16.")
    if not 0 <= crop_margin < 0.5:
        raise ValueError("crop_margin must be at least 0 and less than 0.5.")

    height, width = cell_image.shape[:2]
    margin_y = min(int(height * crop_margin), (height - 1) // 2)
    margin_x = min(int(width * crop_margin), (width - 1) // 2)
    cropped = cell_image[margin_y : height - margin_y, margin_x : width - margin_x]
    interpolation = cv2.INTER_AREA if cropped.shape[0] > size else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (size, size), interpolation=interpolation)

    lab_image = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    border = max(2, size // 12)
    border_pixels = np.concatenate(
        (
            lab_image[:border].reshape(-1, 3),
            lab_image[-border:].reshape(-1, 3),
            lab_image[border:-border, :border].reshape(-1, 3),
            lab_image[border:-border, -border:].reshape(-1, 3),
        ),
        axis=0,
    )
    background = np.median(border_pixels, axis=0)
    distance = np.linalg.norm(lab_image.astype(np.float32) - background, axis=2)
    distance_image = np.clip(distance, 0, 255).astype(np.uint8)
    otsu_threshold, _ = cv2.threshold(
        distance_image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    foreground = np.where(distance_image > max(12, otsu_threshold), 255, 0).astype(
        np.uint8
    )
    foreground = cv2.morphologyEx(
        foreground,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )

    component_count, component_labels, stats, _ = cv2.connectedComponentsWithStats(
        foreground, connectivity=8
    )
    if component_count <= 1:
        return np.zeros((size, size), dtype=np.uint8)
    largest_area = int(stats[1:, cv2.CC_STAT_AREA].max())
    keep = np.zeros(component_count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(3, int(largest_area * 0.02))
    foreground = np.where(keep[component_labels], 255, 0).astype(np.uint8)

    points = cv2.findNonZero(foreground)
    if points is None:
        return np.zeros((size, size), dtype=np.uint8)
    x, y, object_width, object_height = cv2.boundingRect(points)
    silhouette = foreground[y : y + object_height, x : x + object_width]
    target_size = max(1, int(size * 0.78))
    scale = min(target_size / object_width, target_size / object_height)
    normalized_width = max(1, int(round(object_width * scale)))
    normalized_height = max(1, int(round(object_height * scale)))
    silhouette = cv2.resize(
        silhouette,
        (normalized_width, normalized_height),
        interpolation=cv2.INTER_NEAREST,
    )
    normalized = np.zeros((size, size), dtype=np.uint8)
    left = (size - normalized_width) // 2
    top = (size - normalized_height) // 2
    normalized[top : top + normalized_height, left : left + normalized_width] = (
        silhouette
    )
    return normalized


class QueenTemplateMatcher:
    """Score each cell against reference queen silhouettes."""

    def __init__(self, templates: Sequence[Image], *, size: int = 64) -> None:
        if not templates:
            raise ValueError("At least one queen reference template is required.")
        self._size = size
        self._templates = tuple(
            normalize_queen_cell(template, size=size) for template in templates
        )
        if any(not np.any(template) for template in self._templates):
            raise ValueError(
                "Each queen template must contain a visible foreground shape."
            )

    def score(self, cell_image: Image) -> float:
        normalized = normalize_queen_cell(cell_image, size=self._size)
        if not np.any(normalized):
            return 0.0
        scores = [
            float(
                cv2.matchTemplate(
                    normalized,
                    template,
                    cv2.TM_CCORR_NORMED,
                )[0, 0]
            )
            for template in self._templates
        ]
        return float(np.clip(max(scores), 0.0, 1.0))


def _validate_cells(cells: Sequence[Sequence[Image]]) -> int:
    board_size = len(cells)
    if board_size == 0 or any(len(row) != board_size for row in cells):
        raise ValueError("Cells must be a non-empty N x N collection.")
    for row in cells:
        for cell in row:
            if (
                not isinstance(cell, np.ndarray)
                or cell.ndim != 3
                or cell.shape[2] != 3
                or cell.dtype != np.uint8
                or cell.size == 0
            ):
                raise ValueError("Every cell must be a non-empty uint8 BGR image.")
    return board_size


def detect_queens(
    cells: Sequence[Sequence[Image]],
    reference_templates: Sequence[Image],
    *,
    queen_threshold: float = 0.90,
    empty_threshold: float = 0.40,
) -> QueenDetectionResult:
    """Classify queen cells and leave intermediate scores for manual review."""
    board_size = _validate_cells(cells)
    if not 0 <= empty_threshold < queen_threshold <= 1:
        raise ValueError("Thresholds must satisfy 0 <= empty < queen <= 1.")
    matcher = QueenTemplateMatcher(reference_templates)

    predictions: list[QueenCellPrediction] = []
    queens: list[Coordinate] = []
    confidences: dict[Coordinate, float] = {}
    cell_scores: dict[Coordinate, float] = {}
    uncertain: list[Coordinate] = []
    debug_image = np.full((board_size * 120, board_size * 120, 3), 245, dtype=np.uint8)

    for row in range(board_size):
        for column in range(board_size):
            coordinate = (row, column)
            score = matcher.score(cells[row][column])
            if score >= queen_threshold:
                status: QueenCellStatus = "queen"
                queens.append(coordinate)
                confidences[coordinate] = score
                color = (30, 190, 30)
            elif score <= empty_threshold:
                status = "empty"
                color = (130, 130, 130)
            else:
                status = "uncertain"
                uncertain.append(coordinate)
                color = (0, 165, 255)
            prediction = QueenCellPrediction(coordinate, status, score)
            predictions.append(prediction)
            cell_scores[coordinate] = score

            top, left = row * 120, column * 120
            debug_image[top : top + 120, left : left + 120] = cv2.resize(
                cells[row][column], (120, 120)
            )
            cv2.rectangle(
                debug_image,
                (left + 1, top + 1),
                (left + 118, top + 118),
                color,
                3,
            )
            cv2.putText(
                debug_image,
                f"{status.upper()} {score:.2f}",
                (left + 7, top + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

    return QueenDetectionResult(
        queen_coordinates=queens,
        confidence_scores=confidences,
        cell_scores=cell_scores,
        uncertain_cells=uncertain,
        predictions=tuple(predictions),
        debug_image=debug_image,
    )
