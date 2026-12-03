from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.vision.preprocessing import (
    decode_uploaded_image,
    preprocess_image,
    threshold_grayscale,
)


def encode_test_board() -> bytes:
    image = np.full((400, 400, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (40, 40), (360, 360), (0, 0, 0), 5)
    for position in range(1, 4):
        coordinate = 40 + position * 80
        cv2.line(image, (coordinate, 40), (coordinate, 360), (0, 0, 0), 2)
        cv2.line(image, (40, coordinate), (360, coordinate), (0, 0, 0), 2)

    success, encoded = cv2.imencode(".png", image)
    assert success
    return encoded.tobytes()


def test_decodes_raw_bytes_and_uploaded_stream() -> None:
    encoded = encode_test_board()

    assert decode_uploaded_image(encoded).shape == (400, 400, 3)
    assert decode_uploaded_image(BytesIO(encoded)).shape == (400, 400, 3)


@pytest.mark.parametrize("uploaded_image", [b"", b"not an image"])
def test_rejects_empty_or_undecodable_upload(uploaded_image: bytes) -> None:
    with pytest.raises(ValueError, match="image"):
        decode_uploaded_image(uploaded_image)


def test_preprocesses_and_exposes_debug_images_and_grid_correction() -> None:
    result = preprocess_image(encode_test_board())

    assert result.grayscale.shape == (400, 400)
    assert result.threshold.shape == (400, 400)
    assert result.edges.shape == (400, 400)
    assert result.contours
    assert result.grid_candidates
    assert result.corrected is not None
    assert {
        "original",
        "grayscale",
        "blurred",
        "threshold",
        "edges",
        "contours",
        "perspective_corrected",
    } <= result.debug_images.keys()


def test_selects_square_board_instead_of_larger_wide_banner() -> None:
    image = np.full((800, 1000, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (50, 50), (950, 250), (0, 0, 0), 5)
    board_start, board_end = 300, 700
    cv2.rectangle(image, (board_start, 350), (board_end, 750), (0, 0, 0), 5)
    for position in range(1, 5):
        coordinate = board_start + position * 80
        cv2.line(image, (coordinate, 350), (coordinate, board_end), (0, 0, 0), 2)
        grid_y = 350 + position * 80
        cv2.line(image, (board_start, grid_y), (board_end, grid_y), (0, 0, 0), 2)

    success, encoded = cv2.imencode(".png", image)
    assert success

    result = preprocess_image(encoded.tobytes())

    assert result.corrected is not None
    height, width = result.corrected.shape[:2]
    assert 0.9 <= width / height <= 1.1
    assert width >= 390


def test_preprocessing_keeps_stages_when_no_grid_is_found() -> None:
    blank = np.full((100, 100, 3), 255, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", blank)
    assert success

    result = preprocess_image(encoded.tobytes())

    assert result.contours == ()
    assert result.grid_candidates == ()
    assert result.corrected is None
    assert "perspective_corrected" not in result.debug_images


def test_detects_board_in_screenshot_corpus() -> None:
    screenshots = sorted((Path(__file__).parent / "testphotos").glob("*.png"))
    assert len(screenshots) == 8

    for screenshot in screenshots:
        result = preprocess_image(screenshot.read_bytes())

        assert result.grid_candidates, screenshot.name
        assert result.corrected is not None, screenshot.name
        height, width = result.corrected.shape[:2]
        assert 0.9 <= width / height <= 1.1, screenshot.name


def test_detects_resized_compressed_and_shifted_screenshot() -> None:
    source_path = Path(__file__).parent / "testphotos" / "IMG_5992.png"
    image = cv2.imread(str(source_path))
    transform = np.array([[1, 0, 8], [0, 1, 35]], dtype=np.float32)
    shifted = cv2.warpAffine(
        image,
        transform,
        (image.shape[1], image.shape[0]),
        borderValue=(245, 240, 235),
    )
    resized = cv2.resize(shifted, (720, 1560), interpolation=cv2.INTER_AREA)
    success, encoded = cv2.imencode(
        ".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 55]
    )
    assert success

    result = preprocess_image(encoded.tobytes())

    assert result.corrected is not None
    height, width = result.corrected.shape[:2]
    assert 0.9 <= width / height <= 1.1


def test_threshold_requires_odd_block_size() -> None:
    with pytest.raises(ValueError, match="odd"):
        threshold_grayscale(np.zeros((10, 10), dtype=np.uint8), block_size=4)
