export interface CellCoordinate {
  row: number
  column: number
}

export type RegionGrid = number[][]
export type GridEditMode = 'cats' | 'regions'

export type PlacementConflict =
  | 'duplicate'
  | 'row'
  | 'column'
  | 'region'
  | 'touching'
  | 'outside-board'
