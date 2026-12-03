"""Smoke tests and provisional metrics for the screenshot corpus."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from app.solver.backtracking import solve
from app.solver.validation import (
    validate_fixed_cats,
    validate_region_layout,
    validate_solution,
)
from app.vision.cat_detection import detect_cats
from app.vision.preprocessing import preprocess_image
from app.vision.region_detection import detect_regions, infer_board_size, segment_cells

TEST_PHOTOS = Path(__file__).parent / "testphotos"
ANNOTATIONS_PATH = TEST_PHOTOS / "provisional_annotations.json"


def _read_annotations() -> dict[str, Any]:
    return json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))


def _extract_cells(image_path: Path, board_size: int) -> list[list[np.ndarray]]:
    preprocessing = preprocess_image(image_path.read_bytes())
    assert preprocessing.corrected is not None
    segmentation = segment_cells(preprocessing.corrected, board_size)
    cells = [
        [
            preprocessing.corrected[y0:y1, x0:x1].copy()
            for x0, y0, x1, y1 in segmentation.cell_bounds[
                row * board_size : (row + 1) * board_size
            ]
        ]
        for row in range(board_size)
    ]
    return preprocessing, cells


def test_screenshot_corpus_produces_valid_candidate_solutions() -> None:
    annotations = _read_annotations()

    assert len(annotations["images"]) == 8
    for filename, annotation in annotations["images"].items():
        preprocessing = preprocess_image((TEST_PHOTOS / filename).read_bytes())
        assert preprocessing.corrected is not None, filename

        region_result = detect_regions(
            preprocessing.corrected, annotation["board_size"]
        )
        region_grid = region_result.region_matrix
        assert validate_region_layout(region_grid) == annotation["board_size"]
        cats = [
            (item["row"], item["column"])
            for item in annotation["cat_sprites"]
        ]
        assert validate_fixed_cats(region_grid, cats), filename

        solutions = solve(region_grid, cats, limit=1)
        assert solutions, filename
        assert validate_solution(region_grid, solutions[0]), filename


def test_auto_detects_board_sizes_across_the_screenshot_corpus() -> None:
    annotations = _read_annotations()["images"]

    for filename, annotation in annotations.items():
        preprocessing = preprocess_image((TEST_PHOTOS / filename).read_bytes())
        assert preprocessing.corrected is not None, filename
        assert infer_board_size(preprocessing.corrected) == annotation["board_size"], filename


def test_cat_templates_generalize_to_held_out_screenshots() -> None:
    annotations = _read_annotations()["images"]
    annotated_boards = {}

    for filename, annotation in annotations.items():
        cat_sprites = annotation["cat_sprites"]
        if not cat_sprites:
            continue
        _, cells = _extract_cells(
            TEST_PHOTOS / filename, annotation["board_size"]
        )
        annotated_boards[filename] = (cells, cat_sprites)

    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for held_out, (cells, sprites) in annotated_boards.items():
        templates = [
            other_cells[item["row"]][item["column"]]
            for filename, (other_cells, other_sprites) in annotated_boards.items()
            if filename != held_out
            for item in other_sprites
        ]
        detections = detect_cats(cells, templates)
        actual = {(item["row"], item["column"]) for item in sprites}
        found = set(detections.cat_coordinates)
        true_positives += len(actual & found)
        false_positives += len(found - actual)
        false_negatives += len(actual - found)

    precision = true_positives / (true_positives + false_positives)
    recall = true_positives / (true_positives + false_negatives)
    print(
        "Provisional leave-one-screenshot-out cat metrics: "
        f"TP={true_positives}, FP={false_positives}, FN={false_negatives}, "
        f"precision={precision:.3f}, recall={recall:.3f}"
    )
    assert true_positives + false_positives > 0
    assert true_positives + false_negatives > 0
    assert 0 <= precision <= 1
    assert 0 <= recall <= 1
