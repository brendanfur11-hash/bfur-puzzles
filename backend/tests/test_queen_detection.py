import cv2
import numpy as np

from app.vision.queen_detection import detect_queens, normalize_queen_cell


def make_queen_cell(background: tuple[int, int, int]) -> np.ndarray:
    image = np.full((96, 96, 3), background, dtype=np.uint8)
    ink = (15, 15, 20)
    cv2.rectangle(image, (28, 62), (68, 70), ink, cv2.FILLED)
    cv2.fillPoly(
        image,
        [
            np.array([[30, 60], [25, 34], [39, 45], [48, 25], [57, 45], [71, 34], [66, 60]])
        ],
        ink,
    )
    return image


def test_queen_template_matching_ignores_background_color() -> None:
    template = make_queen_cell((230, 230, 230))
    empty = np.full((96, 96, 3), (60, 130, 220), dtype=np.uint8)

    result = detect_queens(
        [[make_queen_cell((60, 130, 220)), empty], [empty, empty]],
        [template],
    )

    assert result.queen_coordinates == [(0, 0)]
    assert result.confidence_scores[(0, 0)] >= 0.9
    assert result.debug_image.shape == (240, 240, 3)


def test_queen_normalization_returns_centered_binary_silhouette() -> None:
    normalized = normalize_queen_cell(make_queen_cell((30, 120, 210)))

    assert normalized.shape == (64, 64)
    assert set(np.unique(normalized)) <= {0, 255}
    assert np.count_nonzero(normalized) > 0
