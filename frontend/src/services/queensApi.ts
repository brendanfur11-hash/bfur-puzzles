import type { CellCoordinate, RegionGrid } from '../types'
import { requestJson } from './apiClient'

export interface QueenConfidence {
  row: number
  column: number
  confidence: number
}

export interface QueensRecognitionResponse {
  board_size: number
  recognized_grid: RegionGrid
  region_colors: string[]
  region_confidences: number[][]
  uncertain_regions: CellCoordinate[]
  detected_queens: CellCoordinate[]
  queen_confidences: QueenConfidence[]
  uncertain_queens: CellCoordinate[]
  warnings: string[]
  debug_visualization: string
}

export interface QueensSolveResponse {
  solutions: CellCoordinate[][]
  solutions_found: number
  max_solutions: number
  limited: boolean
  multiple_solutions: boolean
  message: string
}

export function recognizeQueensPuzzle(
  image: File,
  boardSize: number | null,
  signal?: AbortSignal,
): Promise<QueensRecognitionResponse> {
  const formData = new FormData()
  formData.append('image', image)
  if (boardSize !== null) {
    formData.append('board_size', String(boardSize))
  }

  return requestJson<QueensRecognitionResponse>(
    '/api/queens/recognize',
    { method: 'POST', body: formData, signal },
    'LinkedIn Queens',
  )
}

export function solveQueensGrid(
  boardSize: number,
  regions: RegionGrid,
  fixedQueens: CellCoordinate[],
  maxSolutions = 10,
  signal?: AbortSignal,
): Promise<QueensSolveResponse> {
  return requestJson<QueensSolveResponse>(
    '/api/queens/solve-grid',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        board_size: boardSize,
        regions,
        fixed_queens: fixedQueens,
        max_solutions: maxSolutions,
      }),
      signal,
    },
    'LinkedIn Queens',
  )
}
