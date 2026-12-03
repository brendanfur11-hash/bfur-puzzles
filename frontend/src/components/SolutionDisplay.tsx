import type { CellCoordinate, GameType } from '../types'

interface SolutionDisplayProps {
  gameType: GameType
  solutions: CellCoordinate[][]
  selectedSolutionIndex: number
  multipleSolutions: boolean | null
  limited?: boolean
  onSelectSolution: (index: number) => void
  onTryAnother: () => void
}

function coordinateLabel({ row, column }: CellCoordinate) {
  return `${String.fromCharCode(65 + column)}${row + 1}`
}

function SolutionDisplay({
  gameType,
  solutions,
  selectedSolutionIndex,
  multipleSolutions,
  limited = false,
  onSelectSolution,
  onTryAnother,
}: SolutionDisplayProps) {
  const catCoordinates = solutions[selectedSolutionIndex] ?? []
  const pieceName = gameType === 'linkedin-queens' ? 'queens' : 'cats'
  const isQueens = gameType === 'linkedin-queens'

  return (
    <aside className="solution-card" aria-labelledby="solution-title">
      <div className="solution-card-header">
        <div className="solution-check" aria-hidden="true">
          <svg viewBox="0 0 24 24">
            <path d="m6 12.5 4 4 8-9" />
          </svg>
        </div>
        <div>
          <span className="solution-kicker">SOLVED</span>
          <h3 id="solution-title">
            {multipleSolutions ? 'More than one solution' : 'A valid solution'}
          </h3>
        </div>
      </div>

      <p className="solution-summary">
        {isQueens
          ? 'Every row, column, and colored region has one queen. No queens touch.'
          : 'Every row, column, and colored region has one cat. No neighboring paws.'}
        {multipleSolutions
          ? ' Multiple solutions can point to a misread region; review the board colors before trusting a result. Choose a solution below to preview it.'
          : ''}
        {limited ? ' The displayed solutions are capped; additional solutions may exist.' : ''}
      </p>

      <div className="solution-stats">
        <div>
          <span className="stat-value">{String(catCoordinates.length).padStart(2, '0')}</span>
          <span className="stat-label">{isQueens ? 'QUEENS PLACED' : 'CATS PLACED'}</span>
        </div>
      </div>

      {solutions.length > 1 && (
        <div className="solution-picker" aria-label="Choose a solution">
          {solutions.map((_, index) => (
            <button
              aria-pressed={selectedSolutionIndex === index}
              className={selectedSolutionIndex === index ? 'is-selected' : ''}
              key={index}
              onClick={() => onSelectSolution(index)}
              type="button"
            >
              Solution {index + 1}
            </button>
          ))}
          {(multipleSolutions === true || limited) && (
            <span className="solution-more-note">Additional solutions may exist.</span>
          )}
        </div>
      )}

      <div className="coordinate-section">
        <div className="coordinate-heading">
          <span>SOLUTION COORDINATES</span>
          <span className="coordinate-count">{catCoordinates.length} {pieceName}</span>
        </div>
        <div className="coordinate-list">
          {catCoordinates.map((coordinate) => (
            <span className="coordinate-chip" key={coordinateLabel(coordinate)}>
              {isQueens ? <span className="chip-queen" aria-hidden="true">♛</span> : (
                <img className="chip-cat" src="/cat.png" alt="" />
              )}
              {coordinateLabel(coordinate)}
            </span>
          ))}
        </div>
      </div>

      <div className="solution-footer">
        <span><i /> All puzzle rules satisfied</span>
        <button type="button" onClick={onTryAnother}>
          {isQueens ? 'Edit another board' : 'Try another image'} <span>↗</span>
        </button>
      </div>
    </aside>
  )
}

export default SolutionDisplay
