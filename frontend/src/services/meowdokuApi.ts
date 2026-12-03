import type { CellCoordinate, RegionGrid } from '../types'

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  (import.meta.env.DEV ? 'http://localhost:8000' : '')

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

export interface CatConfidence {
  row: number
  column: number
  confidence: number
}

export interface PuzzleRecognitionResponse {
  board_size: number
  recognized_grid: RegionGrid
  region_colors: string[]
  detected_cats: CellCoordinate[]
  cat_confidences: CatConfidence[]
  uncertain_cats: CellCoordinate[]
  warnings: string[]
}

export interface GridSolveResponse {
  solution: CellCoordinate[]
  solutions: CellCoordinate[][]
  multiple_solutions: boolean | null
}

async function requestJson<T>(path: string, init: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init)
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new ApiError(
      import.meta.env.DEV
        ? 'Could not reach the MeowDoku backend. Check that it is running at localhost:8000.'
        : 'Could not reach the MeowDoku backend. Check your connection and try again.',
      0,
    )
  }

  let body: unknown
  try {
    body = await response.json()
  } catch {
    throw new ApiError(
      response.ok
        ? 'The backend returned an unreadable response.'
        : `The request failed with status ${response.status}.`,
      response.status,
    )
  }

  if (!response.ok) {
    const detail =
      typeof body === 'object' && body !== null && 'detail' in body
        ? body.detail
        : undefined
    const message =
      typeof detail === 'string'
        ? detail
        : Array.isArray(detail)
          ? detail
              .map((item) =>
                typeof item === 'object' &&
                item !== null &&
                'msg' in item &&
                typeof item.msg === 'string'
                  ? item.msg
                  : 'Invalid request.',
              )
              .join(' ')
          : `The request failed with status ${response.status}.`
    throw new ApiError(message, response.status)
  }

  return body as T
}

export function recognizePuzzle(
  image: File,
  boardSize: number | null,
  signal?: AbortSignal,
): Promise<PuzzleRecognitionResponse> {
  const formData = new FormData()
  formData.append('image', image)
  if (boardSize !== null) {
    formData.append('board_size', String(boardSize))
  }

  return requestJson<PuzzleRecognitionResponse>('/api/meowdoku/recognize', {
    method: 'POST',
    body: formData,
    signal,
  })
}

export function solveCorrectedGrid(
  regionGrid: RegionGrid,
  knownCats: CellCoordinate[],
  signal?: AbortSignal,
): Promise<GridSolveResponse> {
  return requestJson<GridSolveResponse>('/api/meowdoku/solve-grid', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      region_grid: regionGrid,
      known_cats: knownCats,
      solution_limit: 10,
    }),
    signal,
  })
}
