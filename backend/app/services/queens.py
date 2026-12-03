"""Recognition and solving orchestration for LinkedIn Queens."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from app.solver.validation import Coordinate, validate_region_layout
from app.solvers.queens import solve_queens
from app.vision.preprocessing import decode_uploaded_image, preprocess_image
from app.vision.queen_detection import QueenDetectionResult, detect_queens
from app.vision.region_detection import (
    RegionDetectionResult,
    detect_regions,
    infer_board_size,
    score_region_assignments,
)

Image: TypeAlias = NDArray[np.uint8]
MAX_BOARD_SIZE = 12
REGION_CONFIDENCE_THRESHOLD = 0.62


class QueensGridNotDetectedError(Exception):
    """No plausible outer Queens board was detected."""


class QueensBoardSizeNotDetectedError(Exception):
    """The detected board has no confidently measurable cell count."""


class QueensRegionLayoutError(Exception):
    """The recognized Queens region matrix is invalid."""


class QueenTemplatesConfigurationError(Exception):
    """Configured queen templates could not be loaded or decoded."""


@dataclass(frozen=True)
class QueensRecognitionResult:
    board_size: int
    region_grid: list[list[int]]
    region_colors: list[str]
    region_confidences: list[list[float]]
    uncertain_regions: list[Coordinate]
    detected_queens: list[Coordinate]
    queen_confidences: dict[Coordinate, float]
    uncertain_queens: list[Coordinate]
    warnings: list[str]
    debug_visualization: Image


@dataclass(frozen=True)
class QueensGridSolveResult:
    solutions: list[list[Coordinate]]
    solutions_found: int
    max_solutions: int
    limited: bool
    multiple_solutions: bool
    message: str


@lru_cache(maxsize=4)
def _load_queen_templates(template_directory: str) -> tuple[Image, ...]:
    directory = Path(template_directory)
    if not directory.is_dir():
        return ()
    template_paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    templates: list[Image] = []
    for path in template_paths:
        try:
            encoded = path.read_bytes()
        except OSError as error:
            raise QueenTemplatesConfigurationError(
                f"Could not read queen template: {path.name}"
            ) from error
        try:
            templates.append(decode_uploaded_image(encoded))
        except ValueError as error:
            raise QueenTemplatesConfigurationError(
                f"Queen template is not a valid image: {path.name}"
            ) from error
    return tuple(templates)


def _configured_queen_template_directory() -> str:
    default_directory = (
        Path(__file__).resolve().parents[2] / "sample_images" / "queen_templates"
    )
    return os.environ.get(
        "LINKEDIN_QUEEN_TEMPLATES_DIR", str(default_directory)
    )


def _extract_cells(
    image: Image, region_result: RegionDetectionResult
) -> list[list[Image]]:
    board_size = region_result.segmentation.board_size
    return [
        [
            image[y0:y1, x0:x1].copy()
            for x0, y0, x1, y1 in region_result.segmentation.cell_bounds[
                row * board_size : (row + 1) * board_size
            ]
        ]
        for row in range(board_size)
    ]


def _overlay_queens(
    image: Image,
    queen_result: QueenDetectionResult,
    cell_bounds: tuple[tuple[int, int, int, int], ...],
    board_size: int,
) -> Image:
    visualization = image.copy()
    for row, column in queen_result.queen_coordinates:
        x0, y0, x1, y1 = cell_bounds[row * board_size + column]
        center = ((x0 + x1) // 2, (y0 + y1) // 2)
        radius = max(7, int(min(x1 - x0, y1 - y0) * 0.22))
        cv2.circle(visualization, center, radius, (30, 190, 30), 2)
        cv2.putText(
            visualization,
            "Q",
            (center[0] - radius // 2, center[1] + radius // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.35, min(0.8, radius / 25)),
            (30, 190, 30),
            2,
            cv2.LINE_AA,
        )
    for row, column in queen_result.uncertain_cells:
        x0, y0, x1, y1 = cell_bounds[row * board_size + column]
        center = ((x0 + x1) // 2, (y0 + y1) // 2)
        cv2.circle(
            visualization,
            center,
            max(6, int(min(x1 - x0, y1 - y0) * 0.18)),
            (0, 165, 255),
            2,
        )
    return visualization


def recognize_queens_screenshot(
    image_bytes: bytes, *, board_size: int | None = None
) -> QueensRecognitionResult:
    """Detect the board and regions; use templates for queens when configured.

    No representative Queens screenshots are currently included in the project,
    so queen template matching is opt-in. Without reference templates, the
    returned queen list is empty and the frontend must let users mark queens.
    """
    if board_size is not None and not 4 <= board_size <= MAX_BOARD_SIZE:
        raise ValueError(f"Board size must be between 4 and {MAX_BOARD_SIZE}.")

    preprocessing = preprocess_image(image_bytes)
    if preprocessing.corrected is None:
        raise QueensGridNotDetectedError("Could not detect a quadrilateral puzzle grid.")
    corrected = preprocessing.corrected

    if board_size is None:
        try:
            board_size = infer_board_size(
                corrected, min_board_size=4, max_board_size=MAX_BOARD_SIZE
            )
        except ValueError as error:
            raise QueensBoardSizeNotDetectedError(str(error)) from error

    try:
        region_result = detect_regions(corrected, board_size)
        validate_region_layout(region_result.region_matrix)
        region_confidences = score_region_assignments(
            region_result.segmentation, region_result.region_matrix
        )
    except ValueError as error:
        raise QueensRegionLayoutError(str(error)) from error

    uncertain_regions = [
        (row, column)
        for row in range(board_size)
        for column in range(board_size)
        if region_confidences[row][column] < REGION_CONFIDENCE_THRESHOLD
    ]

    warnings: list[str] = []
    detected_queens: list[Coordinate] = []
    queen_confidences: dict[Coordinate, float] = {}
    uncertain_queens: list[Coordinate] = []
    debug_visualization = region_result.debug_visualization
    templates = _load_queen_templates(_configured_queen_template_directory())
    if not templates:
        warnings.append(
            "Queen templates are not configured, so queen positions were not "
            "auto-detected. Mark any pre-placed queens manually."
        )
    else:
        try:
            queen_result = detect_queens(_extract_cells(corrected, region_result), templates)
        except ValueError as error:
            warnings.append(
                "Automatic queen recognition was unavailable; mark queens "
                f"manually. ({error})"
            )
        else:
            detected_queens = queen_result.queen_coordinates
            queen_confidences = queen_result.confidence_scores
            uncertain_queens = queen_result.uncertain_cells
            debug_visualization = _overlay_queens(
                region_result.debug_visualization,
                queen_result,
                region_result.segmentation.cell_bounds,
                board_size,
            )
            if uncertain_queens:
                warnings.append(
                    "Some queen cells were uncertain; review the board and mark "
                    "or remove queens manually."
                )

    if uncertain_regions:
        warnings.append(
            "Some region colors were ambiguous; edit the highlighted cells "
            "before solving."
        )

    return QueensRecognitionResult(
        board_size=board_size,
        region_grid=region_result.region_matrix,
        region_colors=region_result.region_colors,
        region_confidences=region_confidences,
        uncertain_regions=uncertain_regions,
        detected_queens=detected_queens,
        queen_confidences=queen_confidences,
        uncertain_queens=uncertain_queens,
        warnings=warnings,
        debug_visualization=debug_visualization,
    )


def solve_queens_grid(
    board_size: int,
    region_grid: list[list[int]],
    fixed_queens: list[Coordinate],
    *,
    max_solutions: int = 2,
) -> QueensGridSolveResult:
    """Validate a corrected Queens board and detect uniqueness up to its cap."""
    if (
        not isinstance(max_solutions, int)
        or isinstance(max_solutions, bool)
        or not 1 <= max_solutions <= 100
    ):
        raise ValueError("Solution limit must be between 1 and 100.")
    if (
        not isinstance(board_size, int)
        or isinstance(board_size, bool)
        or not 4 <= board_size <= MAX_BOARD_SIZE
    ):
        raise ValueError(f"Board size must be between 4 and {MAX_BOARD_SIZE}.")

    try:
        actual_size = validate_region_layout(region_grid)
    except ValueError as error:
        raise ValueError(str(error)) from error
    if actual_size != board_size:
        raise ValueError("Board size must match the region matrix dimensions.")

    found = solve_queens(
        region_grid,
        fixed_queens=fixed_queens,
        max_solutions=max_solutions + 1,
    )
    limited = len(found) > max_solutions
    solutions = found[:max_solutions]
    if not solutions:
        message = "No valid Queens solution matches the regions and fixed queens."
    elif limited:
        message = f"Found at least {max_solutions + 1} solutions; results were capped."
    elif len(solutions) > 1:
        message = f"Found {len(solutions)} valid solutions."
    else:
        message = "Found one valid solution."

    return QueensGridSolveResult(
        solutions=solutions,
        solutions_found=len(solutions),
        max_solutions=max_solutions,
        limited=limited,
        multiple_solutions=limited or len(solutions) > 1,
        message=message,
    )
