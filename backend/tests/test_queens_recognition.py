from types import SimpleNamespace

import numpy as np

from app.services import queens
from app.vision.region_detection import (
    CellSegmentation,
    RegionDetectionResult,
    score_region_assignments,
)


def _region_result() -> RegionDetectionResult:
    board_size = 4
    cell_bounds = tuple(
        (column * 20, row * 20, (column + 1) * 20, (row + 1) * 20)
        for row in range(board_size)
        for column in range(board_size)
    )
    lab_colors = np.array(
        [
            [45 + row * 50, 130, 130]
            for row in range(board_size)
            for _column in range(board_size)
        ],
        dtype=np.float32,
    )
    segmentation = CellSegmentation(
        board_size=board_size,
        lab_colors=lab_colors,
        cell_bounds=cell_bounds,
        x_boundaries=(0, 20, 40, 60, 80),
        y_boundaries=(0, 20, 40, 60, 80),
    )
    return RegionDetectionResult(
        region_matrix=[[row for _ in range(board_size)] for row in range(board_size)],
        region_colors=["#aa0000", "#00aa00", "#0000aa", "#aaaa00"],
        segmentation=segmentation,
        debug_visualization=np.zeros((80, 80, 3), dtype=np.uint8),
    )


def test_region_assignment_confidence_matrix_uses_color_separation() -> None:
    result = _region_result()

    confidence = score_region_assignments(result.segmentation, result.region_matrix)

    assert len(confidence) == 4
    assert all(len(row) == 4 for row in confidence)
    assert all(0 <= score <= 1 for row in confidence for score in row)
    assert all(score > 0.9 for row in confidence for score in row)


def test_recognition_without_queen_templates_returns_manual_fallback(monkeypatch) -> None:
    result = _region_result()
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    monkeypatch.setattr(
        queens,
        "preprocess_image",
        lambda image_bytes: SimpleNamespace(corrected=image),
    )
    monkeypatch.setattr(queens, "detect_regions", lambda image, size: result)
    monkeypatch.setattr(queens, "_load_queen_templates", lambda directory: ())

    recognition = queens.recognize_queens_screenshot(b"synthetic", board_size=4)

    assert recognition.detected_queens == []
    assert recognition.uncertain_queens == []
    assert recognition.region_grid == result.region_matrix
    assert any("Mark any pre-placed queens manually" in warning for warning in recognition.warnings)
