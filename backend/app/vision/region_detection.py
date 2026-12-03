"""Color sampling and region labeling for perspective-corrected boards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
LabColors = NDArray[np.float32]
GridBoundaries = tuple[Sequence[int], Sequence[int]]


@dataclass(frozen=True)
class CellSegmentation:
    """Median Lab color sampled from each cell, in row-major order."""

    board_size: int
    lab_colors: LabColors
    cell_bounds: tuple[tuple[int, int, int, int], ...]
    x_boundaries: tuple[int, ...]
    y_boundaries: tuple[int, ...]


@dataclass(frozen=True)
class RegionDetectionResult:
    """Region IDs, color samples, and an annotated image for inspection."""

    region_matrix: list[list[int]]
    segmentation: CellSegmentation
    debug_visualization: Image


def _validate_board_size(board_size: int) -> None:
    if not isinstance(board_size, int) or isinstance(board_size, bool) or board_size < 1:
        raise ValueError("Board size must be a positive integer.")


def _resolve_boundaries(
    image: Image,
    board_size: int,
    grid_boundaries: GridBoundaries | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    height, width = image.shape[:2]
    if grid_boundaries is None:
        x_values = np.linspace(0, width, board_size + 1).round().astype(int)
        y_values = np.linspace(0, height, board_size + 1).round().astype(int)
    else:
        if len(grid_boundaries) != 2:
            raise ValueError("Grid boundaries must contain x and y boundary coordinates.")
        x_values = np.asarray(grid_boundaries[0])
        y_values = np.asarray(grid_boundaries[1])

    for values, expected_count, extent, axis in (
        (x_values, board_size + 1, width, "x"),
        (y_values, board_size + 1, height, "y"),
    ):
        if (
            values.ndim != 1
            or len(values) != expected_count
            or not np.issubdtype(values.dtype, np.integer)
            or values[0] != 0
            or values[-1] != extent
            or np.any(np.diff(values) <= 0)
        ):
            raise ValueError(
                f"{axis}-boundaries must be {expected_count} increasing integer "
                f"coordinates spanning 0 through {extent}."
            )

    return (
        tuple(int(value) for value in x_values),
        tuple(int(value) for value in y_values),
    )


def segment_cells(
    image: Image,
    board_size: int,
    *,
    grid_boundaries: GridBoundaries | None = None,
    sample_margin: float = 0.08,
) -> CellSegmentation:
    """Sample cell corners and return robust median colors in CIE Lab.

    The optional boundaries are coordinate lists ``(x_edges, y_edges)`` with
    N+1 values each, including the image edges. If omitted, the rectified
    image is divided evenly. Four interior corner patches avoid central cat
    sprites; low-saturation pixels such as white X marks are excluded before
    taking the median. The margin excludes grid lines and antialiased edges.
    """
    _validate_board_size(board_size)
    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or image.size == 0
    ):
        raise ValueError("Expected a non-empty three-channel uint8 BGR image.")
    if not 0 <= sample_margin < 0.5:
        raise ValueError("sample_margin must be at least 0 and less than 0.5.")

    x_edges, y_edges = _resolve_boundaries(image, board_size, grid_boundaries)
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    colors: list[NDArray[np.float32]] = []
    bounds: list[tuple[int, int, int, int]] = []

    for row in range(board_size):
        y0, y1 = y_edges[row], y_edges[row + 1]
        cell_height = y1 - y0
        patch_height = max(1, round(cell_height * 0.16))
        y_positions = (
            y0 + round(cell_height * sample_margin),
            y0 + round(cell_height * (1 - sample_margin - 0.16)),
        )
        for column in range(board_size):
            x0, x1 = x_edges[column], x_edges[column + 1]
            cell_width = x1 - x0
            patch_width = max(1, round(cell_width * 0.16))
            x_positions = (
                x0 + round(cell_width * sample_margin),
                x0 + round(cell_width * (1 - sample_margin - 0.16)),
            )
            patches = [
                (
                    lab_image[py : py + patch_height, px : px + patch_width],
                    saturation[py : py + patch_height, px : px + patch_width],
                )
                for py in y_positions
                for px in x_positions
            ]
            if any(patch.size == 0 for patch, _ in patches):
                raise ValueError("Each grid cell must contain at least one sample pixel.")

            pixels = np.concatenate([patch.reshape(-1, 3) for patch, _ in patches])
            saturations = np.concatenate(
                [cell_saturation.ravel() for _, cell_saturation in patches]
            )
            colored_pixels = pixels[saturations > 15]
            sample = colored_pixels if colored_pixels.size else pixels
            colors.append(np.median(sample, axis=0).astype(np.float32))
            bounds.append((x0, y0, x1, y1))

    return CellSegmentation(
        board_size=board_size,
        lab_colors=np.stack(colors),
        cell_bounds=tuple(bounds),
        x_boundaries=x_edges,
        y_boundaries=y_edges,
    )


def label_regions(
    segmentation: CellSegmentation, *, max_iterations: int = 30
) -> list[list[int]]:
    """Cluster sampled colors into N labels without assuming equal region sizes.

    K-means-style center updates use median-scaled Lab features, allowing
    modest color variation while each region receives as many cells as its
    color warrants. For M=N² cells and N regions, the iterative solver costs
    O(I·M·N) time and O(M·N) temporary memory, where I is the iteration cap.

    This color-only method cannot distinguish regions with identical colors or
    recover cell boundaries that were not supplied/detected. Strong lighting
    gradients, shadows, or color variation within a region can also reduce
    accuracy; review the debug visualization for ambiguous boards.
    """
    board_size = segmentation.board_size
    _validate_board_size(board_size)
    cell_count = board_size * board_size
    if segmentation.lab_colors.shape != (cell_count, 3):
        raise ValueError("Segmentation must contain one three-channel color per cell.")
    if not np.isfinite(segmentation.lab_colors).all():
        raise ValueError("Sampled cell colors must be finite.")
    if (
        not isinstance(max_iterations, int)
        or isinstance(max_iterations, bool)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer.")

    observations = segmentation.lab_colors.astype(np.float64)
    medians = np.median(observations, axis=0)
    deviations = np.median(np.abs(observations - medians), axis=0)
    scales = np.maximum(1.0, 1.4826 * deviations)
    features = (observations - medians) / scales

    first_center = int(np.argmin(np.sum(features**2, axis=1)))
    center_indices = [first_center]
    minimum_distances = np.sum((features - features[first_center]) ** 2, axis=1)
    for _ in range(1, board_size):
        next_center = int(np.argmax(minimum_distances))
        center_indices.append(next_center)
        distance = np.sum((features - features[next_center]) ** 2, axis=1)
        minimum_distances = np.minimum(minimum_distances, distance)
    centers = features[center_indices].copy()

    labels = np.full(cell_count, -1, dtype=np.int32)
    for _ in range(max_iterations):
        distances = np.sum((features[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        next_labels = np.argmin(distances, axis=1)
        if np.array_equal(next_labels, labels):
            break
        labels = next_labels
        for region_id in range(board_size):
            if not np.any(labels == region_id):
                raise ValueError(
                    "Could not distinguish N colored regions; some cell colors are "
                    "indistinguishable."
                )
            centers[region_id] = features[labels == region_id].mean(axis=0)

    if len(np.unique(labels)) != board_size:
        raise ValueError(
            "Could not distinguish N colored regions; some cell colors are "
            "indistinguishable."
        )

    region_centers = np.stack(
        [observations[labels == region_id].mean(axis=0) for region_id in range(board_size)]
    )
    center_distances = np.linalg.norm(
        region_centers[:, None, :] - region_centers[None, :, :], axis=2
    )
    np.fill_diagonal(center_distances, np.inf)
    if board_size > 1 and np.any(center_distances < 1.0):
        raise ValueError(
            "Some regions have indistinguishable sampled colors; check the image "
            "or provide clearer cell samples."
        )

    return labels.reshape(board_size, board_size).tolist()


def draw_region_ids(
    image: Image,
    segmentation: CellSegmentation,
    region_matrix: Sequence[Sequence[int]],
) -> Image:
    """Overlay cell labels and grid boundaries on a copy of the input image."""
    board_size = segmentation.board_size
    if len(region_matrix) != board_size or any(
        len(row) != board_size for row in region_matrix
    ):
        raise ValueError("Region matrix dimensions must match the board size.")

    visualization = image.copy()
    for boundary in segmentation.x_boundaries:
        cv2.line(
            visualization,
            (boundary, 0),
            (boundary, image.shape[0] - 1),
            (255, 255, 255),
            1,
        )
    for boundary in segmentation.y_boundaries:
        cv2.line(
            visualization,
            (0, boundary),
            (image.shape[1] - 1, boundary),
            (255, 255, 255),
            1,
        )

    for row in range(board_size):
        for column in range(board_size):
            x0, y0, x1, y1 = segmentation.cell_bounds[row * board_size + column]
            center_x, center_y = (x0 + x1) // 2, (y0 + y1) // 2
            label = str(region_matrix[row][column])
            font_scale = max(0.4, min(1.0, min(x1 - x0, y1 - y0) / 80))
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2
            )
            cv2.rectangle(
                visualization,
                (center_x - text_width // 2 - 5, center_y - text_height // 2 - 5),
                (center_x + text_width // 2 + 5, center_y + text_height // 2 + baseline + 5),
                (0, 0, 0),
                cv2.FILLED,
            )
            cv2.putText(
                visualization,
                label,
                (center_x - text_width // 2, center_y + text_height // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    return visualization


def detect_regions(
    image: Image,
    board_size: int,
    *,
    grid_boundaries: GridBoundaries | None = None,
    sample_margin: float = 0.08,
    max_iterations: int = 30,
) -> RegionDetectionResult:
    """Sample cells, label color regions, and produce an annotated debug image."""
    segmentation = segment_cells(
        image,
        board_size,
        grid_boundaries=grid_boundaries,
        sample_margin=sample_margin,
    )
    region_matrix = label_regions(segmentation, max_iterations=max_iterations)
    visualization = draw_region_ids(image, segmentation, region_matrix)
    return RegionDetectionResult(
        region_matrix=region_matrix,
        segmentation=segmentation,
        debug_visualization=visualization,
    )
