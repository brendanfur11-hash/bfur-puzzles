import type { CSSProperties } from 'react'
import type {
  CellCoordinate,
  GameType,
  GridEditMode,
  PlacementConflict,
  RegionGrid,
} from '../types'
import { cellKey } from '../gridValidation'

interface PuzzleGridProps {
  gameType: GameType
  regionGrid: RegionGrid
  regionColors: string[]
  recognizedPieces: CellCoordinate[]
  fixedPieces: CellCoordinate[]
  userConfirmedPieces: CellCoordinate[]
  uncertainPieces: CellCoordinate[]
  solutionPieces: CellCoordinate[]
  regionConfidences?: number[][]
  pieceConfidences?: Array<CellCoordinate & { confidence: number }>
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
  gameType,
  regionGrid,
  regionColors,
  recognizedPieces,
  fixedPieces,
  userConfirmedPieces,
  uncertainPieces,
  solutionPieces,
  regionConfidences,
  pieceConfidences,
  editMode,
  conflicts,
  invalidRegionCells,
  onCellPress,
}: PuzzleGridProps) {
  const boardSize = regionGrid.length
  const isQueens = gameType === 'linkedin-queens'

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
              const isFixed = containsCoordinate(fixedPieces, rowIndex, columnIndex)
              const isRecognized = containsCoordinate(
                recognizedPieces,
                rowIndex,
                columnIndex,
              )
              const isUserConfirmed = containsCoordinate(
                userConfirmedPieces,
                rowIndex,
                columnIndex,
              )
              const isUncertain = containsCoordinate(
                uncertainPieces,
                rowIndex,
                columnIndex,
              )
              const isSolution = containsCoordinate(
                solutionPieces,
                rowIndex,
                columnIndex,
              )
              const cellConflicts = conflicts.get(key)
              const conflictText = cellConflicts
                ? [...cellConflicts].map((conflict) => {
                    const piece = isQueens ? 'queen' : 'cat'
                    switch (conflict) {
                      case 'duplicate': return `duplicate ${piece} placement`
                      case 'row': return `more than one ${piece} in a row`
                      case 'column': return `more than one ${piece} in a column`
                      case 'region': return `more than one ${piece} in a region`
                      case 'touching': return `${piece}s are touching`
                      case 'outside-board': return `${piece} is outside the board`
                    }
                  }).join(', ')
                : ''
              const markerClass = isFixed
                ? isUserConfirmed
                  ? 'cat-marker--confirmed'
                  : 'cat-marker--plain'
                : isSolution
                  ? 'cat-marker--solution'
                  : 'cat-marker--uncertain'
              const hasPieceImage = !isQueens && (isFixed || isSolution)
              const markerText = isQueens ? '♛' : isRecognized ? '×' : '?'
              const regionConfidence = regionConfidences?.[rowIndex]?.[columnIndex]
              const pieceConfidence = pieceConfidences?.find(
                (piece) => piece.row === rowIndex && piece.column === columnIndex,
              )?.confidence
              const showUnconfirmedDetection = !isQueens && isRecognized && !isFixed

              return (
                <button
                  className={[
                    'puzzle-cell',
                    isFixed || isSolution ? 'is-cat' : '',
                    isUncertain && !isFixed && !isSolution ? 'is-uncertain' : '',
                    isQueens ? 'puzzle-cell--queens' : '',
                    cellConflicts?.size ? 'has-conflict' : '',
                    invalidRegionCells.has(key) ? 'has-region-issue' : '',
                  ].filter(Boolean).join(' ')}
                  key={key}
                  type="button"
                  role="gridcell"
                  aria-label={[
                    `Row ${rowIndex + 1}, column ${columnName(columnIndex)}, region ${region + 1}`,
                    isFixed
                      ? isQueens
                        ? 'fixed queen'
                        : isUserConfirmed
                          ? 'user-confirmed cat'
                          : isRecognized
                            ? 'detected cat clue'
                            : 'known cat'
                      : '',
                    showUnconfirmedDetection ? 'detected cat not confirmed' : '',
                    isUncertain ? `uncertain ${isQueens ? 'queen' : 'cat'} detection` : '',
                    isSolution ? `solver solution ${isQueens ? 'queen' : 'cat'}` : '',
                    pieceConfidence === undefined
                      ? ''
                      : `piece recognition confidence ${Math.round(pieceConfidence * 100)} percent`,
                    regionConfidence === undefined
                      ? ''
                      : `region color confidence ${Math.round(regionConfidence * 100)} percent`,
                    conflictText,
                  ].filter(Boolean).join(', ')}
                  title={[
                    `Row ${rowIndex + 1}, ${columnName(columnIndex)}${conflictText ? `: ${conflictText}` : ''}`,
                    regionConfidence === undefined
                      ? ''
                      : `Region color confidence: ${Math.round(regionConfidence * 100)}%.`,
                    pieceConfidence === undefined
                      ? ''
                      : `Piece recognition confidence: ${Math.round(pieceConfidence * 100)}%.`,
                    editMode === 'regions'
                      ? 'Click to apply the selected region color.'
                      : `Click to toggle a fixed ${isQueens ? 'queen' : 'cat'}.`,
                  ].filter(Boolean).join(' ')}
                  style={{
                    '--region-color': regionColors[region] ?? REGION_COLORS[((region % REGION_COLORS.length) + REGION_COLORS.length) % REGION_COLORS.length],
                  } as CSSProperties}
                  onClick={() => onCellPress(coordinate)}
                >
                  {isFixed || showUnconfirmedDetection || isUncertain || isSolution ? (
                    <span
                      className={`cat-marker ${markerClass}${isQueens ? ' queen-marker' : ''}`}
                      aria-hidden="true"
                    >
                      {hasPieceImage ? (
                        <img className="cat-marker-image" src="/cat.png" alt="" />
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
