"""Puzzle recognition pipeline and solver orchestration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from app.solver.validation import Coordinate, validate_fixed_cats, validate_region_layout
from app.solvers.meowdoku import solve_meowdoku as solve
from app.vision.cat_detection import detect_cats
from app.vision.preprocessing import decode_uploaded_image, preprocess_image
from app.vision.region_detection import detect_regions, infer_board_size

Image = NDArray[np.uint8]
MAX_BOARD_SIZE = 12


class PuzzleProcessingError(Exception):
    """Base class for expected puzzle processing failures."""


class InvalidImageError(PuzzleProcessingError):
    """The uploaded bytes are not a supported decodable image."""


class GridNotDetectedError(PuzzleProcessingError):
    """No plausible outer grid boundary was detected in the image."""


class BoardSizeNotDetectedError(PuzzleProcessingError):
    """The detected board does not contain a confidently measurable cell grid."""


class InvalidRegionLayoutError(PuzzleProcessingError):
    """The recognized region matrix does not satisfy puzzle dimensions."""


class CatTemplatesUnavailableError(PuzzleProcessingError):
    """No usable cat reference templates are configured."""


class UnsolvablePuzzleError(PuzzleProcessingError):
    """Recognized clues and regions produce no valid puzzle solution."""


class InvalidCatPlacementsError(PuzzleProcessingError):
    """Known cat coordinates conflict with puzzle rules or board bounds."""


@dataclass(frozen=True)
class PuzzleRecognitionResult:
    """Recognized clues and non-fatal warnings, before solving."""

    board_size: int
    region_grid: list[list[int]]
    region_colors: list[str]
    detected_cats: list[Coordinate]
    cat_confidences: dict[Coordinate, float]
    uncertain_cats: list[Coordinate]
    warnings: list[str]


@dataclass(frozen=True)
class PuzzleSolveResult:
    """Recognized clues, solutions, and non-fatal recognition warnings."""

    board_size: int
    region_grid: list[list[int]]
    region_colors: list[str]
    detected_cats: list[Coordinate]
    cat_confidences: dict[Coordinate, float]
    uncertain_cats: list[Coordinate]
    solutions: list[list[Coordinate]]
    warnings: list[str]


@dataclass(frozen=True)
class GridSolveResult:
    """Solutions for an already-recognized region matrix and fixed cats."""

    solutions: list[list[Coordinate]]


@lru_cache(maxsize=4)
def _load_cat_templates(template_directory: str) -> tuple[Image, ...]:
    directory = Path(template_directory)
    if not directory.is_dir():
        raise CatTemplatesUnavailableError(
            f"Cat template directory does not exist: {directory}"
        )

    template_paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not template_paths:
        raise CatTemplatesUnavailableError(
            f"No cat template images found in: {directory}"
        )

    templates: list[Image] = []
    for path in template_paths:
        try:
            encoded = path.read_bytes()
        except OSError as error:
            raise CatTemplatesUnavailableError(
                f"Could not read cat template: {path.name}"
            ) from error
        try:
            templates.append(decode_uploaded_image(encoded))
        except ValueError as error:
            raise CatTemplatesUnavailableError(
                f"Cat template is not a valid image: {path.name}"
            ) from error
    return tuple(templates)


def _configured_template_directory() -> str:
    default_directory = (
        Path(__file__).resolve().parents[2] / "sample_images" / "cat_templates"
    )
    return os.environ.get("MEOWDOKU_CAT_TEMPLATES_DIR", str(default_directory))


def solve_screenshot(
    image_bytes: bytes, *, board_size: int | None = None, solution_limit: int = 2
) -> PuzzleSolveResult:
    """Recognize and solve a screenshot using configured cat templates."""
    if not 1 <= solution_limit <= 100:
        raise ValueError("Solution limit must be between 1 and 100.")

    recognition = recognize_screenshot(image_bytes, board_size=board_size)
    if not validate_fixed_cats(recognition.region_grid, recognition.detected_cats):
        raise UnsolvablePuzzleError(
            "Recognized cat placements conflict with the row, column, region, "
            "or no-touching rules."
        )

    solutions = solve(
        recognition.region_grid,
        fixed_cats=recognition.detected_cats,
        limit=solution_limit,
    )
    if not solutions:
        raise UnsolvablePuzzleError(
            "No solution is consistent with the recognized regions and cats."
        )

    return PuzzleSolveResult(
        board_size=recognition.board_size,
        region_grid=recognition.region_grid,
        region_colors=recognition.region_colors,
        detected_cats=recognition.detected_cats,
        cat_confidences=recognition.cat_confidences,
        uncertain_cats=recognition.uncertain_cats,
        solutions=solutions,
        warnings=recognition.warnings,
    )


def recognize_screenshot(
    image_bytes: bytes, *, board_size: int | None = None
) -> PuzzleRecognitionResult:
    """Recognize a screenshot without requiring the detected puzzle to be solvable.

    A supplied board size acts as an override; otherwise repeated grid-line
    spacing is used to infer the number of rows and columns.
    """
    if board_size is not None and not 1 <= board_size <= MAX_BOARD_SIZE:
        raise ValueError(f"Board size must be between 1 and {MAX_BOARD_SIZE}.")

    try:
        preprocessing = preprocess_image(image_bytes)
    except ValueError as error:
        raise InvalidImageError(str(error)) from error
    if preprocessing.corrected is None:
        raise GridNotDetectedError("Could not detect a quadrilateral puzzle grid.")

    if board_size is None:
        try:
            board_size = infer_board_size(preprocessing.corrected)
        except ValueError as error:
            raise BoardSizeNotDetectedError(str(error)) from error

    try:
        recognition = detect_regions(preprocessing.corrected, board_size)
        validate_region_layout(recognition.region_matrix)
    except ValueError as error:
        raise InvalidRegionLayoutError(str(error)) from error

    warnings: list[str] = []
    detected_cats: list[Coordinate] = []
    cat_confidences: dict[Coordinate, float] = {}
    uncertain_cats: list[Coordinate] = []

    try:
        templates = _load_cat_templates(_configured_template_directory())
    except CatTemplatesUnavailableError:
        warnings.append(
            "Cat templates are not configured, so only the board and colored "
            "regions were recognized. Add known cats manually before solving."
        )
    else:
        cells = []
        for row in range(board_size):
            cell_row = []
            for column in range(board_size):
                x0, y0, x1, y1 = recognition.segmentation.cell_bounds[
                    row * board_size + column
                ]
                cell_row.append(preprocessing.corrected[y0:y1, x0:x1].copy())
            cells.append(cell_row)

        try:
            cat_result = detect_cats(cells, templates)
        except ValueError as error:
            warnings.append(
                "Automatic cat recognition failed; the board and colored regions "
                f"are available for manual review. ({error})"
            )
        else:
            detected_cats = cat_result.cat_coordinates
            cat_confidences = cat_result.confidence_scores
            uncertain_cats = cat_result.uncertain_cells
            if cat_result.uncertain_cells:
                coordinates = ", ".join(
                    f"({row}, {column})"
                    for row, column in cat_result.uncertain_cells
                )
                warnings.append(
                    "Cat recognition was uncertain for zero-based cell coordinates "
                    f"{coordinates}; those cells were not treated as fixed cats."
                )

    return PuzzleRecognitionResult(
        board_size=board_size,
        region_grid=recognition.region_matrix,
        region_colors=recognition.region_colors,
        detected_cats=detected_cats,
        cat_confidences=cat_confidences,
        uncertain_cats=uncertain_cats,
        warnings=warnings,
    )


def solve_corrected_grid(
    region_grid: list[list[int]],
    known_cats: list[Coordinate],
    *,
    solution_limit: int = 2,
) -> GridSolveResult:
    """Solve a user-corrected grid without re-running image recognition."""
    if not 1 <= solution_limit <= 100:
        raise ValueError("Solution limit must be between 1 and 100.")

    try:
        board_size = validate_region_layout(region_grid)
    except ValueError as error:
        raise InvalidRegionLayoutError(str(error)) from error

    if board_size > MAX_BOARD_SIZE:
        raise InvalidRegionLayoutError(
            f"Board size cannot exceed {MAX_BOARD_SIZE}."
        )

    if not validate_fixed_cats(region_grid, known_cats):
        raise InvalidCatPlacementsError(
            "Known cats must be in bounds and cannot share a row, column, "
            "region, or touching cells."
        )

    solutions = solve(region_grid, fixed_cats=known_cats, limit=solution_limit)
    if not solutions:
        raise UnsolvablePuzzleError(
            "No solution is consistent with the corrected regions and known cats."
        )
    return GridSolveResult(solutions=solutions)
