import type { GameType } from '../types'
import { GAME_OPTIONS } from '../games'
import GameSelector from './GameSelector'

interface HomePageProps {
  selectedGame: GameType
  onSelectGame: (game: GameType) => void
  onOpenGame: () => void
}

function HomePage({ selectedGame, onSelectGame, onOpenGame }: HomePageProps) {
  const selectedOption = GAME_OPTIONS.find(({ id }) => id === selectedGame)

  return (
    <div className="home-page">
      <section className="home-hero" aria-labelledby="home-title">
        <div className="home-copy">
          <h1 id="home-title">Logic puzzles made easy.</h1>
          <p>
            Stuck on a logic puzzle? Explore the solution below.
          </p>
        </div>
        <div className="home-board-art" aria-hidden="true">
          <span /><span /><span /><span /><span /><span /><span /><span /><span />
        </div>
      </section>

      <section className="home-game-card" aria-labelledby="home-game-title">
        <div>
          <span className="section-kicker">GET STARTED</span>
          <h2 id="home-game-title">Choose a puzzle</h2>
          <p>Select a game to open its solver.</p>
        </div>
        <div className="home-game-controls">
          <GameSelector selectedGame={selectedGame} onSelect={onSelectGame} />
          <button className="recognize-button" type="button" onClick={onOpenGame}>
            Open game <span className="button-arrow" aria-hidden="true">→</span>
          </button>
        </div>
        {selectedOption && (
          <p className="home-game-description">{selectedOption.description}</p>
        )}
      </section>

      <nav className="profile-links" aria-label="Find Brendan online">
        <span>BUILT BY BRENDAN FURLONGE</span>
        <div>
          <a
            href="https://github.com/brendanfur11-hash"
            target="_blank"
            rel="noreferrer"
          >
            GitHub <span aria-hidden="true">↗</span>
          </a>
          <a
            href="https://www.linkedin.com/in/brendan-furlonge-70b298316/"
            target="_blank"
            rel="noreferrer"
          >
            LinkedIn <span aria-hidden="true">↗</span>
          </a>
        </div>
      </nav>
    </div>
  )
}

export default HomePage
