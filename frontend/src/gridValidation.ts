import type {
  CellCoordinate,
  PlacementConflict,
  RegionGrid,
} from './types'

export interface RegionGridValidation {
  valid: boolean
  errors: string[]
  invalidCells: Set<string>
}

export type PlacementConflicts = Map<string, Set<PlacementConflict>>

export function cellKey({ row, column }: CellCoordinate): string {
  return `${row},${column}`
}

export function validateRegionGrid(regionGrid: RegionGrid): RegionGridValidation {
  const boardSize = regionGrid.length
  const errors: string[] = []
  const invalidCells = new Set<string>()

  if (boardSize < 4 || boardSize > 10) {
    errors.push('Board size must be between 4×4 and 10×10.')
  }
  if (regionGrid.some((row) => row.length !== boardSize)) {
    errors.push('The region grid must be square.')
    regionGrid.forEach((row, rowIndex) => {
      if (row.length !== boardSize) {
        row.forEach((_, columnIndex) =>
          invalidCells.add(cellKey({ row: rowIndex, column: columnIndex })),
        )
      }
    })
    return { valid: false, errors, invalidCells }
  }

  const regionCells = new Map<number, CellCoordinate[]>()
  regionGrid.forEach((row, rowIndex) =>
    row.forEach((regionId, columnIndex) => {
      const coordinate = { row: rowIndex, column: columnIndex }
      if (!Number.isInteger(regionId) || regionId < 0) {
        errors.push('Region IDs must be non-negative integers.')
        invalidCells.add(cellKey(coordinate))
        return
      }
      const cells = regionCells.get(regionId) ?? []
      cells.push(coordinate)
      regionCells.set(regionId, cells)
    }),
  )

  if (regionCells.size !== boardSize) {
    errors.push(`The grid must contain exactly ${boardSize} distinct regions.`)
  }

  for (const [regionId, cells] of regionCells) {
    if (cells.length !== boardSize) {
      errors.push(
        `Region ${regionId + 1} has ${cells.length} cells; it needs ${boardSize}.`,
      )
      cells.forEach((coordinate) => invalidCells.add(cellKey(coordinate)))
    }
  }

  return { valid: errors.length === 0, errors, invalidCells }
}

export function findPlacementConflicts(
  regionGrid: RegionGrid,
  cats: CellCoordinate[],
): PlacementConflicts {
  const boardSize = regionGrid.length
  const conflicts: PlacementConflicts = new Map()
  const addConflict = (coordinate: CellCoordinate, type: PlacementConflict) => {
    const key = cellKey(coordinate)
    const current = conflicts.get(key) ?? new Set<PlacementConflict>()
    current.add(type)
    conflicts.set(key, current)
  }

  cats.forEach((cat) => {
    if (
      cat.row < 0 ||
      cat.column < 0 ||
      cat.row >= boardSize ||
      cat.column >= boardSize ||
      !regionGrid[cat.row] ||
      cat.column >= regionGrid[cat.row].length
    ) {
      addConflict(cat, 'outside-board')
    }
  })

  for (let firstIndex = 0; firstIndex < cats.length; firstIndex += 1) {
    const first = cats[firstIndex]
    if (
      first.row < 0 ||
      first.column < 0 ||
      first.row >= boardSize ||
      first.column >= boardSize ||
      regionGrid[first.row]?.[first.column] === undefined
    ) {
      continue
    }

    for (let secondIndex = firstIndex + 1; secondIndex < cats.length; secondIndex += 1) {
      const second = cats[secondIndex]
      if (
        second.row < 0 ||
        second.column < 0 ||
        second.row >= boardSize ||
        second.column >= boardSize ||
        regionGrid[second.row]?.[second.column] === undefined
      ) {
        continue
      }

      const sameCell = first.row === second.row && first.column === second.column
      if (sameCell) {
        addConflict(first, 'duplicate')
      }
      if (first.row === second.row) {
        addConflict(first, 'row')
        addConflict(second, 'row')
      }
      if (first.column === second.column) {
        addConflict(first, 'column')
        addConflict(second, 'column')
      }
      if (
        regionGrid[first.row][first.column] ===
        regionGrid[second.row][second.column]
      ) {
        addConflict(first, 'region')
        addConflict(second, 'region')
      }
      if (
        Math.abs(first.row - second.row) <= 1 &&
        Math.abs(first.column - second.column) <= 1
      ) {
        addConflict(first, 'touching')
        addConflict(second, 'touching')
      }
    }
  }

  return conflicts
}
