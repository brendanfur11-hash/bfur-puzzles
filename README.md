# MeowDoku Solver

Upload a MeowDoku screenshot, review its detected board and colored regions, add or correct cat clues, and find valid solutions. The interface supports boards from 4x4 through 12x12; select the image's board size before recognition.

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

Board and region detection do not require templates. Cat recognition is optional and uses reference images in `backend/sample_images/cat_templates/` or in the directory set by `MEOWDOKU_CAT_TEMPLATES_DIR`. Without templates, recognition returns the board and regions with a warning; add known cats manually in the grid editor.

## Deploy

The root `vercel.json` configures the Vite frontend and FastAPI backend as Vercel services. `/api/*` routes to the backend; all other paths route to the frontend.
