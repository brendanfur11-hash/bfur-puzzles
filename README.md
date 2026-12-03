# MeowDoku Solver

Upload a MeowDoku screenshot, review the detected regions and cats, correct the board, and find valid solutions.

## Run locally

Start the API from `backend/`:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

In another terminal, start the frontend from `frontend/`:

```powershell
npm install
npm run dev
```

Run backend tests from `backend/` with `python -m pytest`.

Cat recognition requires reference images in `backend/sample_images/cat_templates/` or in the directory set by `MEOWDOKU_CAT_TEMPLATES_DIR`.

## Deploy

The root `vercel.json` configures the Vite frontend and FastAPI backend as Vercel services. `/api/*` routes to the backend; all other paths route to the frontend.
