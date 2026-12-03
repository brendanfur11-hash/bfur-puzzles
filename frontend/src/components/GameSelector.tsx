import type { GameType } from '../types'

interface GameSelectorProps {
  selectedGame: GameType
  onSelect: (game: GameType) => void
}

function GameSelector({ selectedGame, onSelect }: GameSelectorProps) {
  return (
    <nav className="game-selector" aria-label="Choose a puzzle">
      <button
        type="button"
        aria-pressed={selectedGame === 'meowdoku'}
        className={selectedGame === 'meowdoku' ? 'is-selected' : ''}
        onClick={() => onSelect('meowdoku')}
      >
        MeowDoku
      </button>
      <button
        type="button"
        aria-pressed={selectedGame === 'linkedin-queens'}
        className={selectedGame === 'linkedin-queens' ? 'is-selected' : ''}
        onClick={() => onSelect('linkedin-queens')}
      >
        LinkedIn Queens
      </button>
    </nav>
  )
}

export default GameSelector
