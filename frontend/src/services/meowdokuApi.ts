import type { CellCoordinate, RegionGrid } from '../types'
import { requestJson } from './apiClient'
export { ApiError } from './apiClient'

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
  }, 'MeowDoku')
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
  }, 'MeowDoku')
}
