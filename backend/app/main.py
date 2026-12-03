"""FastAPI application for the MeowDoku solver."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.queens_routes import router as queens_router
from app.api.routes import router

app = FastAPI(
    title="BFur Puzzles API",
    version="1.0.0",
    description=(
        "MeowDoku endpoints are available under `/api/meowdoku`; LinkedIn Queens "
        "recognition and solving are available under `/api/queens`. Interactive "
        "API documentation is available at `/docs`."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(router)
app.include_router(queens_router)
