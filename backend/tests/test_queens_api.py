import numpy as np
from fastapi.testclient import TestClient

from app.api import queens_routes
from app.main import app
from app.services.queens import QueensRecognitionResult

client = TestClient(app)
FOUR_BY_FOUR_REGIONS = [
    [0, 0, 1, 1],
    [0, 0, 1, 1],
    [2, 2, 3, 3],
    [2, 2, 3, 3],
]


def test_queens_solve_grid_returns_solutions_and_limit_metadata() -> None:
    response = client.post(
        "/api/queens/solve-grid",
        json={
            "board_size": 4,
            "regions": FOUR_BY_FOUR_REGIONS,
            "fixed_queens": [],
            "max_solutions": 2,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["solutions_found"] == 2
    assert body["max_solutions"] == 2
    assert body["limited"] is False
    assert body["multiple_solutions"] is True
    assert len(body["solutions"]) == 2


def test_queens_solve_grid_reports_valid_unsatisfiable_board() -> None:
    response = client.post(
        "/api/queens/solve-grid",
        json={
            "board_size": 4,
            "regions": FOUR_BY_FOUR_REGIONS,
            "fixed_queens": [{"row": 0, "column": 0}],
        },
    )

    assert response.status_code == 200
    assert response.json()["solutions_found"] == 0
    assert response.json()["multiple_solutions"] is False


def test_queens_solve_grid_rejects_conflicting_fixed_queens() -> None:
    response = client.post(
        "/api/queens/solve-grid",
        json={
            "board_size": 4,
            "regions": FOUR_BY_FOUR_REGIONS,
            "fixed_queens": [
                {"row": 0, "column": 0},
                {"row": 0, "column": 2},
            ],
        },
    )

    assert response.status_code == 422
    assert "Fixed queens" in response.json()["detail"]


def test_queens_solve_grid_rejects_mismatched_board_size() -> None:
    response = client.post(
        "/api/queens/solve-grid",
        json={
            "board_size": 5,
            "regions": FOUR_BY_FOUR_REGIONS,
            "fixed_queens": [],
        },
    )

    assert response.status_code == 422
    assert "match" in response.json()["detail"]


def test_queens_recognition_returns_confidence_and_debug_image(monkeypatch) -> None:
    monkeypatch.setattr(
        queens_routes,
        "recognize_queens_screenshot",
        lambda image_bytes, *, board_size: QueensRecognitionResult(
            board_size=4,
            region_grid=FOUR_BY_FOUR_REGIONS,
            region_colors=["#d64c28", "#3bb45a", "#2752d2", "#dac827"],
            region_confidences=[[0.9] * 4 for _ in range(4)],
            uncertain_regions=[],
            detected_queens=[(0, 1)],
            queen_confidences={(0, 1): 0.96},
            uncertain_queens=[],
            warnings=["Queen templates are not configured."],
            debug_visualization=np.zeros((64, 64, 3), dtype=np.uint8),
        ),
    )

    response = client.post(
        "/api/queens/recognize",
        files={"image": ("puzzle.png", b"image bytes", "image/png")},
        data={"board_size": "4"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["region_confidences"][0][0] == 0.9
    assert body["queen_confidences"] == [
        {"row": 0, "column": 1, "confidence": 0.96}
    ]
    assert body["debug_visualization"].startswith("data:image/png;base64,")
