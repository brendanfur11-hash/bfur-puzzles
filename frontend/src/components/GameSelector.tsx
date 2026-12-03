import type { GameType } from '../types'
import { GAME_OPTIONS } from '../games'

interface GameSelectorProps {
  selectedGame: GameType
  onSelect: (game: GameType) => void
}

function GameSelector({ selectedGame, onSelect }: GameSelectorProps) {
  return (
    <label className="game-selector">
      <span className="visually-hidden">Choose a puzzle game</span>
      <select
        aria-label="Choose a puzzle game"
        value={selectedGame}
        onChange={(event) => {
          const option = GAME_OPTIONS.find(({ id }) => id === event.target.value)
          if (option) onSelect(option.id)
        }}
      >
        {GAME_OPTIONS.map(({ id, label }) => (
          <option key={id} value={id}>{label}</option>
        ))}
      </select>
    </label>
  )
}

export default GameSelector
