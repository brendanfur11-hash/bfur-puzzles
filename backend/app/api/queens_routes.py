"""FastAPI endpoints for LinkedIn Queens recognition and solving."""

from __future__ import annotations

import base64
from typing import Annotated

import cv2
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.api.routes import (
    MAX_BOARD_SIZE,
    CoordinateResponse,
    _read_uploaded_image,
)
from app.services.queens import (
    QueenTemplatesConfigurationError,
    QueensBoardSizeNotDetectedError,
    QueensGridNotDetectedError,
    QueensRegionLayoutError,
    recognize_queens_screenshot,
    solve_queens_grid,
)
from app.vision.preprocessing import Image

router = APIRouter(prefix="/api/queens", tags=["LinkedIn Queens"])


class QueenConfidenceResponse(CoordinateResponse):
    confidence: float = Field(ge=0, le=1)


class QueensRecognitionResponse(BaseModel):
    board_size: int
    recognized_grid: list[list[int]]
    region_colors: list[str]
    region_confidences: list[list[float]]
    uncertain_regions: list[CoordinateResponse]
    detected_queens: list[CoordinateResponse]
    queen_confidences: list[QueenConfidenceResponse]
    uncertain_queens: list[CoordinateResponse]
    warnings: list[str]
    debug_visualization: str


class QueensSolveGridRequest(BaseModel):
    board_size: int = Field(ge=4, le=MAX_BOARD_SIZE)
    regions: list[list[int]]
    fixed_queens: list[CoordinateResponse] = Field(default_factory=list)
    max_solutions: int = Field(default=2, ge=1, le=100)


class QueensSolveGridResponse(BaseModel):
    solutions: list[list[CoordinateResponse]]
    solutions_found: int
    max_solutions: int
    limited: bool
    multiple_solutions: bool
    message: str


def _coordinates(
    coordinates: list[tuple[int, int]],
) -> list[CoordinateResponse]:
    return [CoordinateResponse(row=row, column=column) for row, column in coordinates]


def _encode_debug_image(image: Image) -> str:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Could not encode the Queens debug visualization.")
    return f"data:image/png;base64,{base64.b64encode(encoded).decode('ascii')}"


@router.post(
    "/recognize",
    response_model=QueensRecognitionResponse,
    summary="Recognize a LinkedIn Queens screenshot",
    description=(
        "Detect the board and colored regions. Queen recognition requires "
        "screenshot-derived templates; without them, queen positions are left "
        "for manual entry and correction."
    ),
)
async def recognize_queens(
    image: Annotated[
        UploadFile,
        File(description="Queens screenshot (JPEG, PNG, or WebP; maximum 10 MiB)."),
    ],
    board_size: Annotated[
        int | None,
        Form(ge=4, le=MAX_BOARD_SIZE),
    ] = None,
) -> QueensRecognitionResponse:
    image_bytes = await _read_uploaded_image(image)
    try:
        result = await run_in_threadpool(
            recognize_queens_screenshot, image_bytes, board_size=board_size
        )
    except QueensGridNotDetectedError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except QueensBoardSizeNotDetectedError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except QueensRegionLayoutError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except QueenTemplatesConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return QueensRecognitionResponse(
        board_size=result.board_size,
        recognized_grid=result.region_grid,
        region_colors=result.region_colors,
        region_confidences=result.region_confidences,
        uncertain_regions=_coordinates(result.uncertain_regions),
        detected_queens=_coordinates(result.detected_queens),
        queen_confidences=[
            QueenConfidenceResponse(row=row, column=column, confidence=confidence)
            for (row, column), confidence in result.queen_confidences.items()
        ],
        uncertain_queens=_coordinates(result.uncertain_queens),
        warnings=result.warnings,
        debug_visualization=_encode_debug_image(result.debug_visualization),
    )


@router.post(
    "/solve-grid",
    response_model=QueensSolveGridResponse,
    summary="Solve a corrected LinkedIn Queens grid",
    description=(
        "Submit an N×N region ID matrix and zero-based fixed queen coordinates. "
        "Each row, column, and region receives exactly one queen; queens cannot touch."
    ),
)
async def solve_corrected_queens_grid(
    request: QueensSolveGridRequest,
) -> QueensSolveGridResponse:
    fixed_queens = [
        (queen.row, queen.column) for queen in request.fixed_queens
    ]
    try:
        result = await run_in_threadpool(
            solve_queens_grid,
            request.board_size,
            request.regions,
            fixed_queens,
            max_solutions=request.max_solutions,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return QueensSolveGridResponse(
        solutions=[
            _coordinates(solution) for solution in result.solutions
        ],
        solutions_found=result.solutions_found,
        max_solutions=result.max_solutions,
        limited=result.limited,
        multiple_solutions=result.multiple_solutions,
        message=result.message,
    )
