# MeowDoku Solver

Upload a MeowDoku screenshot, review its detected board and colored regions, add or correct cat clues, and find valid solutions. Board size is inferred from grid-line spacing, with a manual 4x4–12x12 override when an image is ambiguous. Region colors are sampled from cell edges to reduce interference from centered cat icons and marks; the editor lets you repaint cells when region classification needs correction.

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

Board and region detection do not require templates. Cat recognition is optional and uses reference images in `backend/sample_images/cat_templates/` or in the directory set by `MEOWDOKU_CAT_TEMPLATES_DIR`. Without templates, recognition returns the board and regions with a warning; add known cats manually in the grid editor. Automatic board-size inference relies on visible, evenly spaced grid lines, and strong glare, occlusion, or low-contrast boundaries may require selecting the size manually.

## Deploy

The root `vercel.json` configures the Vite frontend and FastAPI backend as Vercel services. `/api/*` routes to the backend; all other paths route to the frontend.
