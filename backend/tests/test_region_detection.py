import cv2
import numpy as np
import pytest

from app.solver.validation import validate_region_layout
from app.vision.region_detection import (
    detect_regions,
    infer_board_size,
    label_regions,
    segment_cells,
)


REGION_LAYOUT = [
    [0, 0, 1, 1],
    [0, 0, 2, 1],
    [3, 3, 2, 1],
    [3, 3, 2, 2],
]
REGION_COLORS = [
    (40, 70, 210),
    (50, 180, 60),
    (210, 80, 40),
    (20, 200, 220),
]


def make_sample_board(
    region_layout: list[list[int]] = REGION_LAYOUT,
) -> np.ndarray:
    cell_size = 80
    image = np.zeros((4 * cell_size, 4 * cell_size, 3), dtype=np.uint8)
    rng = np.random.default_rng(42)

    for row in range(4):
        for column in range(4):
            base_color = np.array(REGION_COLORS[region_layout[row][column]])
            y0, y1 = row * cell_size, (row + 1) * cell_size
            x0, x1 = column * cell_size, (column + 1) * cell_size
            variation = rng.integers(-4, 5, size=(cell_size, cell_size, 1))
            image[y0:y1, x0:x1] = np.clip(base_color + variation, 0, 255)

    for boundary in range(0, image.shape[0] + 1, cell_size):
        cv2.line(image, (0, boundary), (image.shape[1] - 1, boundary), (0, 0, 0), 2)
        cv2.line(image, (boundary, 0), (boundary, image.shape[0] - 1), (0, 0, 0), 2)

    lighting = np.linspace(-6, 6, image.shape[1], dtype=np.float32)[None, :, None]
    image = np.clip(image.astype(np.float32) + lighting, 0, 255).astype(np.uint8)
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert success
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def assert_same_partition(
    expected: list[list[int]], actual: list[list[int]]
) -> None:
    expected_flat = [label for row in expected for label in row]
    actual_flat = [label for row in actual for label in row]
    for left in range(len(expected_flat)):
        for right in range(len(expected_flat)):
            assert (expected_flat[left] == expected_flat[right]) == (
                actual_flat[left] == actual_flat[right]
            )


def test_detects_irregular_color_regions_with_noise_and_returns_debug_image() -> None:
    image = make_sample_board()

    result = detect_regions(image, board_size=4)

    assert len(result.region_matrix) == 4
    assert all(len(row) == 4 for row in result.region_matrix)
    assert_same_partition(REGION_LAYOUT, result.region_matrix)
    assert validate_region_layout(result.region_matrix) == 4
    assert result.debug_visualization.shape == image.shape
    assert not np.array_equal(result.debug_visualization, image)
    assert len(result.region_colors) == 4
    assert all(color.startswith("#") and len(color) == 7 for color in result.region_colors)
    for source_region, source_bgr in enumerate(REGION_COLORS):
        row, column = next(
            (row, column)
            for row in range(4)
            for column in range(4)
            if REGION_LAYOUT[row][column] == source_region
        )
        detected_region = result.region_matrix[row][column]
        detected_rgb = np.array(
            [
                int(result.region_colors[detected_region][index : index + 2], 16)
                for index in (1, 3, 5)
            ]
        )
        expected_rgb = np.array(source_bgr[::-1])
        assert np.linalg.norm(detected_rgb - expected_rgb) < 25


def test_infers_board_size_from_grid_line_spacing() -> None:
    assert infer_board_size(make_sample_board()) == 4


def test_rejects_board_size_inference_without_grid_lines() -> None:
    with pytest.raises(ValueError, match="Could not confidently determine"):
        infer_board_size(np.full((320, 320, 3), 255, dtype=np.uint8))


def test_detects_regions_with_unequal_cell_counts() -> None:
    region_layout = [
        [0, 1, 1, 2],
        [1, 2, 2, 2],
        [3, 3, 3, 3],
        [3, 3, 3, 3],
    ]
    image = make_sample_board(region_layout)

    result = detect_regions(image, board_size=4)

    assert_same_partition(region_layout, result.region_matrix)
    assert sorted(np.bincount(np.array(result.region_matrix).ravel()).tolist()) == [
        1, 3, 4, 8
    ]
    assert validate_region_layout(result.region_matrix) == 4


def test_edge_ring_sampling_ignores_centered_cat_and_white_cross_overlays() -> None:
    image = make_sample_board()
    cell_size = 80
    cv2.line(image, (8, 8), (72, 72), (255, 255, 255), 14)
    cv2.line(image, (72, 8), (8, 72), (255, 255, 255), 14)
    cv2.circle(image, (2 * cell_size + 40, 2 * cell_size + 40), 27, (10, 10, 10), -1)
    cv2.ellipse(
        image,
        (2 * cell_size + 40, 2 * cell_size + 48),
        (19, 12),
        0,
        0,
        360,
        (245, 245, 245),
        -1,
    )

    result = detect_regions(image, board_size=4)

    assert_same_partition(REGION_LAYOUT, result.region_matrix)


def test_segmentation_accepts_explicit_nonuniform_grid_boundaries() -> None:
    image = np.zeros((90, 100, 3), dtype=np.uint8)
    image[:45, :30] = REGION_COLORS[0]
    image[:45, 30:] = REGION_COLORS[1]
    image[45:, :30] = REGION_COLORS[2]
    image[45:, 30:] = REGION_COLORS[3]

    segmentation = segment_cells(
        image,
        board_size=2,
        grid_boundaries=([0, 30, 100], [0, 45, 90]),
    )

    assert segmentation.cell_bounds == (
        (0, 0, 30, 45),
        (30, 0, 100, 45),
        (0, 45, 30, 90),
        (30, 45, 100, 90),
    )


def test_rejects_bad_grid_boundaries_and_board_size() -> None:
    image = make_sample_board()

    with pytest.raises(ValueError, match="x-boundaries"):
        segment_cells(
            image,
            4,
            grid_boundaries=(
                [0, 80, 160, 240, 319],
                [0, 80, 160, 240, 320],
            ),
        )
    with pytest.raises(ValueError, match="positive integer"):
        segment_cells(image, 0)


def test_rejects_color_samples_that_cannot_separate_regions() -> None:
    image = np.full((80, 80, 3), 120, dtype=np.uint8)
    segmentation = segment_cells(image, 2)

    with pytest.raises(ValueError, match="indistinguishable"):
        label_regions(segmentation)
