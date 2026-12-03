"""FastAPI application for the MeowDoku solver."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router

app = FastAPI(
    title="MeowDoku Solver API",
    version="1.0.0",
    description=(
        "Use `/api/meowdoku/recognize` to inspect screenshot recognition, then "
        "submit corrected regions and cat clues to `/api/meowdoku/solve-grid`. "
        "The combined `/api/meowdoku/solve` endpoint is also available. Interactive "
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
