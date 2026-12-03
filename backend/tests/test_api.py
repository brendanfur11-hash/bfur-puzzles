import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.services.meowdoku import (
    BoardSizeNotDetectedError,
    CatTemplatesUnavailableError,
    GridNotDetectedError,
    GridSolveResult,
    InvalidImageError,
    InvalidRegionLayoutError,
    PuzzleRecognitionResult,
    PuzzleSolveResult,
    UnsolvablePuzzleError,
)

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_recognize_endpoint_returns_conflicting_detections_for_review(monkeypatch) -> None:
    def fake_recognize_screenshot(image_bytes: bytes, *, board_size: int):
        assert image_bytes == b"puzzle image"
        assert board_size == 4
        return PuzzleRecognitionResult(
            board_size=4,
            region_grid=[
                [0, 0, 1, 1],
                [0, 2, 2, 1],
                [3, 2, 1, 3],
                [3, 3, 2, 0],
            ],
            region_colors=["#d64c28", "#3bb45a", "#2752d2", "#dac827"],
            detected_cats=[(0, 0), (0, 1)],
            cat_confidences={(0, 0): 0.96, (0, 1): 0.91},
            uncertain_cats=[],
            warnings=["Detected cats conflict; check row 1."],
        )

    monkeypatch.setattr(routes, "recognize_screenshot", fake_recognize_screenshot)
    response = client.post(
        "/api/meowdoku/recognize",
        files={"image": ("puzzle.png", b"puzzle image", "image/png")},
        data={"board_size": "4"},
    )

    assert response.status_code == 200
    assert response.json()["detected_cats"] == [
        {"row": 0, "column": 0},
        {"row": 0, "column": 1},
    ]
    assert "solutions" not in response.json()


def test_recognize_endpoint_infers_board_size_when_omitted(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "recognize_screenshot",
        lambda image_bytes, *, board_size: PuzzleRecognitionResult(
            board_size=8,
            region_grid=[[row % 8 for _ in range(8)] for row in range(8)],
            region_colors=["#d64c28"] * 8,
            detected_cats=[],
            cat_confidences={},
            uncertain_cats=[],
            warnings=[],
        ),
    )

    response = client.post(
        "/api/meowdoku/recognize",
        files={"image": ("puzzle.png", b"puzzle image", "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["board_size"] == 8
    assert len(response.json()["region_colors"]) == 8


def test_recognize_endpoint_accepts_12_by_12_board(monkeypatch) -> None:
    region_grid = [
        [(row + column) % 12 for column in range(12)]
        for row in range(12)
    ]
    monkeypatch.setattr(
        routes,
        "recognize_screenshot",
        lambda image_bytes, *, board_size: PuzzleRecognitionResult(
            board_size=board_size,
            region_grid=region_grid,
            region_colors=["#d64c28"] * 12,
            detected_cats=[],
            cat_confidences={},
            uncertain_cats=[],
            warnings=[],
        ),
    )

    response = client.post(
        "/api/meowdoku/recognize",
        files={"image": ("puzzle.png", b"puzzle image", "image/png")},
        data={"board_size": "12"},
    )

    assert response.status_code == 200
    assert response.json()["board_size"] == 12
    assert len(response.json()["recognized_grid"]) == 12


def test_recognize_endpoint_rejects_board_sizes_above_12() -> None:
    response = client.post(
        "/api/meowdoku/recognize",
        files={"image": ("puzzle.png", b"puzzle image", "image/png")},
        data={"board_size": "13"},
    )

    assert response.status_code == 422


def test_solve_endpoint_returns_recognition_and_solution(monkeypatch) -> None:
    def fake_solve_screenshot(
        image_bytes: bytes, *, board_size: int | None, solution_limit: int
    ) -> PuzzleSolveResult:
        assert image_bytes == b"puzzle image"
        assert board_size == 4
        assert solution_limit == 2
        return PuzzleSolveResult(
            board_size=4,
            region_grid=[[0, 0], [1, 1]],
            region_colors=["#d64c28", "#3bb45a"],
            detected_cats=[(0, 0)],
            cat_confidences={(0, 0): 0.96},
            uncertain_cats=[(1, 1)],
            solutions=[[(0, 0), (1, 1)], [(0, 1), (1, 0)]],
            warnings=["One cell is uncertain."],
        )

    monkeypatch.setattr(routes, "solve_screenshot", fake_solve_screenshot)
    response = client.post(
        "/api/meowdoku/solve",
        files={"image": ("puzzle.png", b"puzzle image", "image/png")},
        data={"board_size": "4", "solution_limit": "2"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "board_size": 4,
        "recognized_grid": [[0, 0], [1, 1]],
        "region_colors": ["#d64c28", "#3bb45a"],
        "detected_cats": [{"row": 0, "column": 0}],
        "cat_confidences": [{"row": 0, "column": 0, "confidence": 0.96}],
        "uncertain_cats": [{"row": 1, "column": 1}],
        "solution": [{"row": 0, "column": 0}, {"row": 1, "column": 1}],
        "solutions": [
            [{"row": 0, "column": 0}, {"row": 1, "column": 1}],
            [{"row": 0, "column": 1}, {"row": 1, "column": 0}],
        ],
        "multiple_solutions": True,
        "warnings": ["One cell is uncertain."],
    }


def test_solve_endpoint_rejects_bad_media_type_and_empty_upload() -> None:
    bad_type = client.post(
        "/api/meowdoku/solve",
        files={"image": ("puzzle.txt", b"not an image", "text/plain")},
        data={"board_size": "4"},
    )
    empty = client.post(
        "/api/meowdoku/solve",
        files={"image": ("puzzle.png", b"", "image/png")},
        data={"board_size": "4"},
    )

    assert bad_type.status_code == 415
    assert empty.status_code == 400


def test_solve_endpoint_rejects_oversized_upload() -> None:
    response = client.post(
        "/api/meowdoku/solve",
        files={
            "image": (
                "large.png",
                b"x" * (routes.MAX_UPLOAD_SIZE_BYTES + 1),
                "image/png",
            )
        },
        data={"board_size": "4"},
    )

    assert response.status_code == 413


@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (InvalidImageError("invalid image"), 400),
        (GridNotDetectedError("grid not detected"), 422),
        (BoardSizeNotDetectedError("board size not detected"), 422),
        (InvalidRegionLayoutError("invalid regions"), 422),
        (UnsolvablePuzzleError("no solution"), 422),
        (CatTemplatesUnavailableError("templates missing"), 503),
    ],
)
def test_solve_endpoint_maps_pipeline_errors(
    monkeypatch, error: Exception, status_code: int
) -> None:
    def fail_solve(*args, **kwargs):
        raise error

    monkeypatch.setattr(routes, "solve_screenshot", fail_solve)
    response = client.post(
        "/api/meowdoku/solve",
        files={"image": ("puzzle.png", b"puzzle image", "image/png")},
        data={"board_size": "4"},
    )

    assert response.status_code == status_code
    assert response.json()["detail"] == str(error)


def test_single_requested_solution_does_not_claim_uniqueness(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "solve_screenshot",
        lambda *args, **kwargs: PuzzleSolveResult(
            board_size=4,
            region_grid=[[0]],
            region_colors=["#d64c28"],
            detected_cats=[],
            cat_confidences={},
            uncertain_cats=[],
            solutions=[[(0, 0)]],
            warnings=[],
        ),
    )
    response = client.post(
        "/api/meowdoku/solve",
        files={"image": ("puzzle.png", b"puzzle image", "image/png")},
        data={"board_size": "4", "solution_limit": "1"},
    )

    assert response.status_code == 200
    assert response.json()["multiple_solutions"] is None


def test_solve_grid_endpoint_returns_multiple_solutions(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "solve_corrected_grid",
        lambda *args, **kwargs: GridSolveResult(
            solutions=[
                [(0, 0), (1, 2), (2, 0), (3, 2)],
                [(0, 1), (1, 3), (2, 1), (3, 3)],
            ]
        ),
    )
    response = client.post(
        "/api/meowdoku/solve-grid",
        json={
            "region_grid": [
                [0, 0, 1, 1],
                [0, 2, 2, 1],
                [3, 2, 1, 3],
                [3, 3, 2, 0],
            ],
            "known_cats": [],
            "solution_limit": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["multiple_solutions"] is True
    assert len(response.json()["solutions"]) == 2
    assert response.json()["solution"] == response.json()["solutions"][0]


def test_solve_grid_endpoint_rejects_board_sizes_above_12() -> None:
    board_size = 13
    response = client.post(
        "/api/meowdoku/solve-grid",
        json={
            "region_grid": [
                [(row + column) % board_size for column in range(board_size)]
                for row in range(board_size)
            ],
            "known_cats": [],
        },
    )

    assert response.status_code == 422
    assert "cannot exceed 12" in response.json()["detail"]


def test_solve_grid_endpoint_reports_real_puzzle_ambiguity() -> None:
    response = client.post(
        "/api/meowdoku/solve-grid",
        json={
            "region_grid": [
                [0, 0, 1, 1],
                [0, 0, 1, 1],
                [2, 2, 3, 3],
                [2, 2, 3, 3],
            ],
            "known_cats": [],
            "solution_limit": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["multiple_solutions"] is True
    assert len(response.json()["solutions"]) == 2


@pytest.mark.parametrize(
    ("region_grid", "known_cats", "detail"),
    [
        ([[0, 0], [0, 0]], [], "layout must contain"),
        ([[0, 0], [1, 1]], [{"row": 0, "column": 0}, {"row": 0, "column": 1}], "cannot share"),
    ],
)
def test_solve_grid_endpoint_rejects_invalid_input(
    region_grid: list[list[int]],
    known_cats: list[dict[str, int]],
    detail: str,
) -> None:
    response = client.post(
        "/api/meowdoku/solve-grid",
        json={
            "region_grid": region_grid,
            "known_cats": known_cats,
        },
    )

    assert response.status_code == 422
    assert detail in response.json()["detail"].lower()


def test_solve_grid_endpoint_reports_unsolvable_puzzle(monkeypatch) -> None:
    def fail_solve(*args, **kwargs):
        raise UnsolvablePuzzleError("No solution is consistent with the corrected grid.")

    monkeypatch.setattr(routes, "solve_corrected_grid", fail_solve)
    response = client.post(
        "/api/meowdoku/solve-grid",
        json={
            "region_grid": [[0, 0], [1, 1]],
            "known_cats": [],
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "No solution is consistent with the corrected grid."
    )
