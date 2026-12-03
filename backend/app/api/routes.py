"""FastAPI routes for health checks and MeowDoku solving."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.services.meowdoku import (
    CatTemplatesUnavailableError,
    GridNotDetectedError,
    InvalidCatPlacementsError,
    InvalidImageError,
    InvalidRegionLayoutError,
    PuzzleRecognitionResult,
    PuzzleProcessingError,
    UnsolvablePuzzleError,
    recognize_screenshot,
    solve_corrected_grid,
    solve_screenshot,
)

MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}

router = APIRouter(prefix="/api")


class HealthResponse(BaseModel):
    status: str = "ok"


class CoordinateResponse(BaseModel):
    """A zero-based cell coordinate."""

    row: int = Field(ge=0)
    column: int = Field(ge=0)


class CatConfidenceResponse(CoordinateResponse):
    confidence: float = Field(ge=0, le=1)


class SolveResponse(BaseModel):
    board_size: int
    recognized_grid: list[list[int]]
    detected_cats: list[CoordinateResponse]
    cat_confidences: list[CatConfidenceResponse]
    uncertain_cats: list[CoordinateResponse]
    solution: list[CoordinateResponse]
    solutions: list[list[CoordinateResponse]]
    multiple_solutions: bool | None = Field(
        description="Null when the requested solution limit prevents checking uniqueness."
    )
    warnings: list[str]


class RecognitionResponse(BaseModel):
    board_size: int
    recognized_grid: list[list[int]]
    detected_cats: list[CoordinateResponse]
    cat_confidences: list[CatConfidenceResponse]
    uncertain_cats: list[CoordinateResponse]
    warnings: list[str]


class SolveGridRequest(BaseModel):
    region_grid: list[list[int]]
    known_cats: list[CoordinateResponse]
    solution_limit: int = Field(default=2, ge=1, le=100)


class SolveGridResponse(BaseModel):
    solution: list[CoordinateResponse]
    solutions: list[list[CoordinateResponse]]
    multiple_solutions: bool | None = Field(
        description="Null when the requested solution limit prevents checking uniqueness."
    )


def _coordinate_responses(
    coordinates: list[tuple[int, int]],
) -> list[CoordinateResponse]:
    return [
        CoordinateResponse(row=row, column=column) for row, column in coordinates
    ]


async def _read_uploaded_image(image: UploadFile) -> bytes:
    content_type = (image.content_type or "").split(";", maxsplit=1)[0].strip().lower()
    if content_type not in ALLOWED_IMAGE_TYPES:
        await image.close()
        raise HTTPException(
            status_code=415,
            detail="Upload must use image/jpeg, image/png, or image/webp.",
        )

    try:
        image_bytes = await image.read(MAX_UPLOAD_SIZE_BYTES + 1)
    finally:
        await image.close()

    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(image_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Uploaded image exceeds the 10 MiB size limit.",
        )
    return image_bytes


def _recognition_response(
    result: PuzzleRecognitionResult, board_size: int
) -> RecognitionResponse:
    return RecognitionResponse(
        board_size=board_size,
        recognized_grid=result.region_grid,
        detected_cats=_coordinate_responses(result.detected_cats),
        cat_confidences=[
            CatConfidenceResponse(row=row, column=column, confidence=confidence)
            for (row, column), confidence in result.cat_confidences.items()
        ],
        uncertain_cats=_coordinate_responses(result.uncertain_cats),
        warnings=result.warnings,
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["health"],
    summary="Check backend health",
)
def health_check() -> HealthResponse:
    """Return a simple status response when the API process is reachable."""
    return HealthResponse()


@router.post(
    "/meowdoku/recognize",
    response_model=RecognitionResponse,
    tags=["MeowDoku"],
    summary="Recognize a MeowDoku screenshot without solving it",
    description=(
        "Upload a screenshot and board size to review the detected region grid "
        "and cat clues. Recognition is returned even if the detected cats conflict "
        "or the board has no solution, so the user can correct it before solving."
    ),
    responses={
        400: {"description": "Empty upload or invalid image data."},
        413: {"description": "Image exceeds the upload size limit."},
        415: {"description": "Unsupported image media type."},
        422: {"description": "Grid not detected or invalid region layout."},
        503: {"description": "Cat reference templates are not configured or usable."},
    },
)
async def recognize_meowdoku(
    image: Annotated[
        UploadFile,
        File(description="Puzzle screenshot (JPEG, PNG, or WebP; maximum 10 MiB)."),
    ],
    board_size: Annotated[
        int,
        Form(ge=1, le=16, description="Number of rows and columns in the puzzle."),
    ],
) -> RecognitionResponse:
    """Return image recognition results for review, without attempting to solve."""
    image_bytes = await _read_uploaded_image(image)
    try:
        result = await run_in_threadpool(
            recognize_screenshot, image_bytes, board_size=board_size
        )
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except GridNotDetectedError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except InvalidRegionLayoutError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except CatTemplatesUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PuzzleProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return _recognition_response(result, board_size)


@router.post(
    "/meowdoku/solve",
    response_model=SolveResponse,
    tags=["MeowDoku"],
    summary="Recognize and solve a MeowDoku screenshot",
    description=(
        "Submit the screenshot, known board size, and optional solution limit as "
        "multipart form data. Cat templates are loaded from "
        "`MEOWDOKU_CAT_TEMPLATES_DIR` or `backend/sample_images/cat_templates`."
    ),
    responses={
        400: {"description": "Empty upload or invalid image data."},
        413: {"description": "Image exceeds the upload size limit."},
        415: {"description": "Unsupported image media type."},
        422: {
            "description": (
                "Grid not detected, invalid region layout, or unsolvable puzzle."
            )
        },
        503: {"description": "Cat reference templates are not configured or usable."},
    },
)
async def solve_meowdoku(
    image: Annotated[
        UploadFile,
        File(description="Puzzle screenshot (JPEG, PNG, or WebP; maximum 10 MiB)."),
    ],
    board_size: Annotated[
        int,
        Form(
            ge=1,
            le=16,
            description="Number of rows and columns in the puzzle.",
        ),
    ],
    solution_limit: Annotated[
        int,
        Form(
            ge=1,
            le=100,
            description="Maximum number of solutions to return.",
        ),
    ] = 2,
) -> SolveResponse:
    """Extract regions and cat clues, solve, and return zero-based coordinates."""
    image_bytes = await _read_uploaded_image(image)

    try:
        result = await run_in_threadpool(
            solve_screenshot,
            image_bytes,
            board_size=board_size,
            solution_limit=solution_limit,
        )
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except GridNotDetectedError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except InvalidRegionLayoutError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except UnsolvablePuzzleError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except CatTemplatesUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PuzzleProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return SolveResponse(
        board_size=board_size,
        recognized_grid=result.region_grid,
        detected_cats=_coordinate_responses(result.detected_cats),
        cat_confidences=[
            CatConfidenceResponse(row=row, column=column, confidence=confidence)
            for (row, column), confidence in result.cat_confidences.items()
        ],
        uncertain_cats=_coordinate_responses(result.uncertain_cats),
        solution=_coordinate_responses(result.solutions[0]),
        solutions=[
            _coordinate_responses(solution) for solution in result.solutions
        ],
        multiple_solutions=(
            True
            if len(result.solutions) > 1
            else False
            if solution_limit > 1
            else None
        ),
        warnings=result.warnings,
    )


@router.post(
    "/meowdoku/solve-grid",
    response_model=SolveGridResponse,
    tags=["MeowDoku"],
    summary="Solve a corrected MeowDoku grid",
    description=(
        "Submit the corrected N×N region ID matrix and known cat coordinates as "
        "JSON. Coordinates are zero-based; this endpoint does not process images."
    ),
    responses={
        422: {
            "description": (
                "Invalid region layout, conflicting known cats, or unsolvable puzzle."
            )
        }
    },
)
async def solve_corrected_meowdoku_grid(
    request: SolveGridRequest,
) -> SolveGridResponse:
    """Solve the user-edited board and return up to the requested solution limit."""
    known_cats = [
        (coordinate.row, coordinate.column) for coordinate in request.known_cats
    ]
    try:
        result = await run_in_threadpool(
            solve_corrected_grid,
            request.region_grid,
            known_cats,
            solution_limit=request.solution_limit,
        )
    except InvalidRegionLayoutError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except InvalidCatPlacementsError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except UnsolvablePuzzleError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return SolveGridResponse(
        solution=_coordinate_responses(result.solutions[0]),
        solutions=[
            _coordinate_responses(solution) for solution in result.solutions
        ],
        multiple_solutions=(
            True
            if len(result.solutions) > 1
            else False
            if request.solution_limit > 1
            else None
        ),
    )
