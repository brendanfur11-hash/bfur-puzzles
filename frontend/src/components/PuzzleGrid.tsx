import type { CSSProperties } from 'react'
import type {
  CellCoordinate,
  GridEditMode,
  PlacementConflict,
  RegionGrid,
} from '../types'
import { cellKey } from '../gridValidation'

interface PuzzleGridProps {
  regionGrid: RegionGrid
  regionColors: string[]
  detectedCats: CellCoordinate[]
  knownCats: CellCoordinate[]
  userConfirmedCats: CellCoordinate[]
  uncertainCats: CellCoordinate[]
  solutionCats: CellCoordinate[]
  editMode: GridEditMode
  conflicts: Map<string, Set<PlacementConflict>>
  invalidRegionCells: Set<string>
  onCellPress: (coordinate: CellCoordinate) => void
}

const REGION_COLORS = [
  '#d8d0fc',
  '#bfe8df',
  '#f7d8bd',
  '#d9e8ff',
  '#f4d0e6',
  '#f2e3a9',
  '#c6d9bb',
  '#efc3b9',
  '#c2d4eb',
  '#e5c7f1',
  '#d8e7c2',
  '#f0d1cb',
]

const CONFLICT_LABELS: Record<PlacementConflict, string> = {
  duplicate: 'duplicate cat placement',
  row: 'more than one cat in a row',
  column: 'more than one cat in a column',
  region: 'more than one cat in a region',
  touching: 'cats are touching',
  'outside-board': 'cat is outside the board',
}

function columnName(index: number) {
  return String.fromCharCode(65 + index)
}

function containsCoordinate(
  coordinates: CellCoordinate[],
  row: number,
  column: number,
) {
  return coordinates.some((coordinate) => coordinate.row === row && coordinate.column === column)
}

function PuzzleGrid({
  regionGrid,
  regionColors,
  detectedCats,
  knownCats,
  userConfirmedCats,
  uncertainCats,
  solutionCats,
  editMode,
  conflicts,
  invalidRegionCells,
  onCellPress,
}: PuzzleGridProps) {
  const boardSize = regionGrid.length

  return (
    <div className="board-coordinate-wrap">
      <div
        className="board-column-labels"
        style={{ gridTemplateColumns: `repeat(${boardSize}, minmax(0, 1fr))` }}
        aria-hidden="true"
      >
        {regionGrid[0]?.map((_, column) => <span key={column}>{columnName(column)}</span>)}
      </div>
      <div className="board-main">
        <div
          className="board-row-labels"
          style={{ gridTemplateRows: `repeat(${boardSize}, minmax(0, 1fr))` }}
          aria-hidden="true"
        >
          {regionGrid.map((_, row) => <span key={row}>{row + 1}</span>)}
        </div>
        <div
          className="puzzle-grid"
          role="grid"
          aria-label={`${boardSize} by ${boardSize} editable puzzle grid`}
          style={{ gridTemplateColumns: `repeat(${boardSize}, minmax(0, 1fr))` }}
        >
          {regionGrid.map((row, rowIndex) =>
            row.map((region, columnIndex) => {
              const coordinate = { row: rowIndex, column: columnIndex }
              const key = cellKey(coordinate)
              const isKnown = containsCoordinate(knownCats, rowIndex, columnIndex)
              const isDetected = containsCoordinate(detectedCats, rowIndex, columnIndex)
              const isUserConfirmed = containsCoordinate(
                userConfirmedCats,
                rowIndex,
                columnIndex,
              )
              const isUncertain = containsCoordinate(uncertainCats, rowIndex, columnIndex)
              const isSolution = containsCoordinate(solutionCats, rowIndex, columnIndex)
              const cellConflicts = conflicts.get(key)
              const conflictText = cellConflicts
                ? [...cellConflicts].map((conflict) => CONFLICT_LABELS[conflict]).join(', ')
                : ''
              const markerClass = isKnown
                ? isUserConfirmed || !isDetected
                  ? 'cat-marker--confirmed'
                  : 'cat-marker--detected'
                : isSolution
                  ? 'cat-marker--solution'
                  : 'cat-marker--uncertain'
              const hasCatImage = isKnown || isSolution
              const markerText = isDetected ? '×' : '?'

              return (
                <button
                  className={[
                    'puzzle-cell',
                    isKnown || isSolution ? 'is-cat' : '',
                    isUncertain && !isKnown && !isSolution ? 'is-uncertain' : '',
                    cellConflicts?.size ? 'has-conflict' : '',
                    invalidRegionCells.has(key) ? 'has-region-issue' : '',
                  ].filter(Boolean).join(' ')}
                  key={key}
                  type="button"
                  role="gridcell"
                  aria-label={[
                    `Row ${rowIndex + 1}, column ${columnName(columnIndex)}, region ${region + 1}`,
                    isKnown
                      ? isUserConfirmed
                        ? 'user-confirmed cat'
                        : isDetected
                          ? 'detected cat clue'
                          : 'known cat'
                      : '',
                    isDetected && !isKnown ? 'detected cat not confirmed' : '',
                    isUncertain ? 'uncertain detection' : '',
                    isSolution ? 'solver solution cat' : '',
                    conflictText,
                  ].filter(Boolean).join(', ')}
                  title={[
                    `Row ${rowIndex + 1}, ${columnName(columnIndex)}${conflictText ? `: ${conflictText}` : ''}`,
                    editMode === 'regions'
                      ? 'Click to cycle the region ID.'
                      : 'Click to toggle a known cat.',
                  ].join(' ')}
                  style={{
                    '--region-color': regionColors[region] ?? REGION_COLORS[((region % REGION_COLORS.length) + REGION_COLORS.length) % REGION_COLORS.length],
                  } as CSSProperties}
                  onClick={() => onCellPress(coordinate)}
                >
                  {isKnown || isDetected || isUncertain || isSolution ? (
                    <span className={`cat-marker ${markerClass}`} aria-hidden="true">
                      {hasCatImage ? (
                        <img className="cat-marker-image" src="/cat.jpg" alt="" />
                      ) : markerText}
                    </span>
                  ) : null}
                </button>
              )
            }),
          )}
        </div>
      </div>
    </div>
  )
}

export default PuzzleGrid
