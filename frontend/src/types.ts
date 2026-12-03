export interface CellCoordinate {
  row: number
  column: number
}

export type RegionGrid = number[][]
export type Cell = CellCoordinate
export type GameType = 'meowdoku' | 'linkedin-queens'
export type GridEditMode = 'cats' | 'queens' | 'regions'

export interface Puzzle {
  game: GameType
  boardSize: number
  regions: RegionGrid
  fixedPieces: Cell[]
}

export interface Solution {
  pieces: Cell[]
}

export interface SolverResponse {
  solutions: Cell[][]
  solutionsFound: number
  maxSolutions: number
  limited: boolean
  multipleSolutions: boolean
}

export type PlacementConflict =
  | 'duplicate'
  | 'row'
  | 'column'
  | 'region'
  | 'touching'
  | 'outside-board'
