"""Template-based cat classification for extracted MeowDoku cells.

Collect positive templates by cropping cat cells from actual game screenshots,
including multiple poses, scales, and region colors. Keep screenshots from
different boards in separate train/validation/test splits to avoid near-duplicate
cells leaking across splits. Template scores are similarity scores, not calibrated
probabilities; tune the cat and empty thresholds on labeled validation boards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Coordinate = tuple[int, int]
CellStatus = Literal["cat", "empty", "uncertain"]


class CellScorer(Protocol):
    """Interface for replacing template matching with a trained model."""

    def score(self, cell_image: Image) -> float:
        """Return a cat similarity/confidence score in the range [0, 1]."""


@dataclass(frozen=True)
class CellPrediction:
    """Classification and similarity score for one cell."""

    coordinate: Coordinate
    status: CellStatus
    confidence: float


@dataclass(frozen=True)
class CatDetectionResult:
    """Cat coordinates, scores, uncertain cells, and a labeled debug board."""

    cat_coordinates: list[Coordinate]
    confidence_scores: dict[Coordinate, float]
    cell_scores: dict[Coordinate, float]
    uncertain_cells: list[Coordinate]
    predictions: tuple[CellPrediction, ...]
    debug_image: Image


def normalize_cell_image(
    cell_image: Image, *, size: int = 64, crop_margin: float = 0.08
) -> Image:
    """Remove cell borders/background and center its foreground on a fixed canvas.

    The crop excludes grid lines. The median Lab color around the cell perimeter
    estimates its background; Otsu thresholding on Lab distance creates a
    foreground mask despite changes in region color. Small components are
    removed, then the remaining silhouette is centered and scaled consistently.
    """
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
    cropped = cell_image[
        margin_y : height - margin_y,
        margin_x : width - margin_x,
    ]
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

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    component_count, component_labels, stats, _ = cv2.connectedComponentsWithStats(
        foreground, connectivity=8
    )
    if component_count <= 1:
        return np.zeros((size, size), dtype=np.uint8)

    largest_component = int(stats[1:, cv2.CC_STAT_AREA].max())
    min_component_area = max(3, int(largest_component * 0.02))
    keep = np.zeros(component_count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_component_area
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


class TemplateMatcher:
    """Score cells against normalized cat silhouettes using template matching."""

    def __init__(
        self, reference_templates: Sequence[Image], *, size: int = 64
    ) -> None:
        if not reference_templates:
            raise ValueError("At least one cat reference template is required.")
        self._size = size
        self._templates = tuple(
            normalize_cell_image(template, size=size) for template in reference_templates
        )
        if any(not np.any(template) for template in self._templates):
            raise ValueError("Each cat template must contain a visible foreground shape.")

    def score(self, cell_image: Image) -> float:
        """Return the highest normalized cross-correlation with any template."""
        normalized = normalize_cell_image(cell_image, size=self._size)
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


def _make_debug_image(
    cells: Sequence[Sequence[Image]],
    predictions: Sequence[CellPrediction],
    *,
    cell_size: int = 120,
) -> Image:
    board_size = len(cells)
    debug_image = np.full(
        (board_size * cell_size, board_size * cell_size, 3),
        245,
        dtype=np.uint8,
    )
    colors: dict[CellStatus, tuple[int, int, int]] = {
        "cat": (30, 190, 30),
        "empty": (130, 130, 130),
        "uncertain": (0, 165, 255),
    }

    for prediction in predictions:
        row, column = prediction.coordinate
        top, left = row * cell_size, column * cell_size
        cell = cv2.resize(cells[row][column], (cell_size, cell_size))
        debug_image[top : top + cell_size, left : left + cell_size] = cell
        color = colors[prediction.status]
        cv2.rectangle(
            debug_image,
            (left + 1, top + 1),
            (left + cell_size - 2, top + cell_size - 2),
            color,
            3,
        )
        label = f"{prediction.status.upper()} {prediction.confidence:.2f}"
        cv2.rectangle(
            debug_image,
            (left + 3, top + 3),
            (left + cell_size - 3, top + 23),
            (0, 0, 0),
            cv2.FILLED,
        )
        cv2.putText(
            debug_image,
            label,
            (left + 7, top + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    return debug_image


def classify_cells(
    cells: Sequence[Sequence[Image]],
    scorer: CellScorer,
    *,
    cat_threshold: float = 0.90,
    empty_threshold: float = 0.40,
) -> CatDetectionResult:
    """Classify a cell grid with any scorer implementing ``CellScorer``.

    Scores at or above ``cat_threshold`` are cats, scores at or below
    ``empty_threshold`` are empty, and scores in between are flagged uncertain.
    The latter avoids silently treating ambiguous drawings or decorations as
    cats or empty cells.
    """
    board_size = _validate_cells(cells)
    if not 0 <= empty_threshold < cat_threshold <= 1:
        raise ValueError("Thresholds must satisfy 0 <= empty < cat <= 1.")

    predictions: list[CellPrediction] = []
    cat_coordinates: list[Coordinate] = []
    confidence_scores: dict[Coordinate, float] = {}
    cell_scores: dict[Coordinate, float] = {}
    uncertain_cells: list[Coordinate] = []

    for row in range(board_size):
        for column in range(board_size):
            coordinate = (row, column)
            score = float(scorer.score(cells[row][column]))
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Cell scorer must return a finite score in [0, 1].")
            if score >= cat_threshold:
                status: CellStatus = "cat"
                cat_coordinates.append(coordinate)
                confidence_scores[coordinate] = score
            elif score <= empty_threshold:
                status = "empty"
            else:
                status = "uncertain"
                uncertain_cells.append(coordinate)

            cell_scores[coordinate] = score
            predictions.append(CellPrediction(coordinate, status, score))

    return CatDetectionResult(
        cat_coordinates=cat_coordinates,
        confidence_scores=confidence_scores,
        cell_scores=cell_scores,
        uncertain_cells=uncertain_cells,
        predictions=tuple(predictions),
        debug_image=_make_debug_image(cells, predictions),
    )


def detect_cats(
    cells: Sequence[Sequence[Image]],
    reference_templates: Sequence[Image],
    *,
    cat_threshold: float = 0.90,
    empty_threshold: float = 0.40,
) -> CatDetectionResult:
    """Detect cat cells using screenshot-derived templates and return scores."""
    matcher = TemplateMatcher(reference_templates)
    return classify_cells(
        cells,
        matcher,
        cat_threshold=cat_threshold,
        empty_threshold=empty_threshold,
    )
