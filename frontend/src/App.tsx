import { useEffect, useMemo, useRef, useState } from 'react'
import type { CellCoordinate, GridEditMode, RegionGrid } from './types'
import {
  ApiError,
  recognizePuzzle,
  solveCorrectedGrid,
} from './services/meowdokuApi'
import {
  findPlacementConflicts,
  validateRegionGrid,
} from './gridValidation'
import Header from './components/Header'
import ImageUpload from './components/ImageUpload'
import PuzzleGrid from './components/PuzzleGrid'
import SolutionDisplay from './components/SolutionDisplay'
import './App.css'

type AppPhase = 'idle' | 'recognizing' | 'editing' | 'solving' | 'solved'

const BOARD_SIZES = [4, 5, 6, 7, 8, 9, 10, 11, 12]

function sameCoordinate(first: CellCoordinate, second: CellCoordinate) {
  return first.row === second.row && first.column === second.column
}

function conflictDescription(conflicts: ReturnType<typeof findPlacementConflicts>) {
  return [...conflicts.entries()].map(([key, types]) => {
    const [row, column] = key.split(',').map(Number)
    const names = [...types].map((type) => {
      switch (type) {
        case 'duplicate': return 'duplicate cat'
        case 'row': return 'row conflict'
        case 'column': return 'column conflict'
        case 'region': return 'region conflict'
        case 'touching': return 'touching cats'
        case 'outside-board': return 'outside the board'
      }
    })
    return `Row ${row + 1}, column ${column + 1}: ${names.join(', ')}`
  }).filter((message, index, list) => list.indexOf(message) === index)
}

function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [boardSize, setBoardSize] = useState<number | null>(null)
  const [phase, setPhase] = useState<AppPhase>('idle')
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [workflowError, setWorkflowError] = useState<string | null>(null)
  const [regionGrid, setRegionGrid] = useState<RegionGrid | null>(null)
  const [recognizedRegionGrid, setRecognizedRegionGrid] = useState<RegionGrid | null>(null)
  const [regionColors, setRegionColors] = useState<string[]>([])
  const [selectedRegionId, setSelectedRegionId] = useState(0)
  const [detectedCats, setDetectedCats] = useState<CellCoordinate[]>([])
  const [knownCats, setKnownCats] = useState<CellCoordinate[]>([])
  const [userConfirmedCats, setUserConfirmedCats] = useState<CellCoordinate[]>([])
  const [uncertainCats, setUncertainCats] = useState<CellCoordinate[]>([])
  const [confidenceScores, setConfidenceScores] = useState<number[]>([])
  const [warnings, setWarnings] = useState<string[]>([])
  const [editMode, setEditMode] = useState<GridEditMode>('cats')
  const [solutions, setSolutions] = useState<CellCoordinate[][]>([])
  const [selectedSolutionIndex, setSelectedSolutionIndex] = useState(0)
  const [multipleSolutions, setMultipleSolutions] = useState<boolean | null>(null)
  const previewUrlRef = useRef<string | null>(null)
  const requestControllerRef = useRef<AbortController | null>(null)

  const resetResults = () => {
    setRegionGrid(null)
    setRecognizedRegionGrid(null)
    setRegionColors([])
    setSelectedRegionId(0)
    setDetectedCats([])
    setKnownCats([])
    setUserConfirmedCats([])
    setUncertainCats([])
    setConfidenceScores([])
    setWarnings([])
    setSolutions([])
    setSelectedSolutionIndex(0)
    setMultipleSolutions(null)
    setWorkflowError(null)
    setEditMode('cats')
  }

  const cancelRequest = () => {
    requestControllerRef.current?.abort()
    requestControllerRef.current = null
  }

  useEffect(() => {
    return () => {
      cancelRequest()
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    }
  }, [])

  const updateSelectedFile = (file: File | null) => {
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    const nextPreviewUrl = file ? URL.createObjectURL(file) : null
    previewUrlRef.current = nextPreviewUrl
    setPreviewUrl(nextPreviewUrl)
    setSelectedFile(file)
  }

  const handleFileSelected = (file: File) => {
    cancelRequest()
    updateSelectedFile(file)
    resetResults()
    setUploadError(null)
    setPhase('idle')
  }

  const handleBoardSizeChange = (nextSize: number | null) => {
    setBoardSize(nextSize)
    if (regionGrid) {
      resetResults()
      setPhase('idle')
    }
  }

  const handleRecognize = async () => {
    if (!selectedFile) {
      setUploadError('Choose a puzzle image before starting recognition.')
      return
    }

    cancelRequest()
    const controller = new AbortController()
    requestControllerRef.current = controller
    setUploadError(null)
    setWorkflowError(null)
    resetResults()
    setPhase('recognizing')

    try {
      const result = await recognizePuzzle(selectedFile, boardSize, controller.signal)
      setRegionGrid(result.recognized_grid)
      setRecognizedRegionGrid(result.recognized_grid)
      setRegionColors(result.region_colors)
      setSelectedRegionId(0)
      setDetectedCats(result.detected_cats)
      setKnownCats(result.detected_cats)
      setUserConfirmedCats([])
      setUncertainCats(result.uncertain_cats)
      setConfidenceScores(result.cat_confidences.map(({ confidence }) => confidence))
      setWarnings(result.warnings)
      setPhase('editing')
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') return
      setWorkflowError(
        error instanceof ApiError
          ? error.message
          : 'Puzzle recognition failed. Please try again.',
      )
      setPhase('idle')
    } finally {
      if (requestControllerRef.current === controller) {
        requestControllerRef.current = null
      }
    }
  }

  const regionValidation = useMemo(
    () => regionGrid ? validateRegionGrid(regionGrid) : null,
    [regionGrid],
  )
  const placementConflicts = useMemo(
    () => regionGrid ? findPlacementConflicts(regionGrid, knownCats) : new Map(),
    [regionGrid, knownCats],
  )
  const placementErrors = useMemo(
    () => conflictDescription(placementConflicts),
    [placementConflicts],
  )
  const solution = solutions[selectedSolutionIndex] ?? []
  const activeBoardSize = regionGrid?.length ?? boardSize ?? 0

  const handleCellPress = (coordinate: CellCoordinate) => {
    if (!regionGrid || (phase !== 'editing' && phase !== 'solved')) return
    setWorkflowError(null)
    setSolutions([])
    setSelectedSolutionIndex(0)
    setMultipleSolutions(null)
    setPhase('editing')

    if (editMode === 'regions') {
      const nextGrid = regionGrid.map((row) => [...row])
      nextGrid[coordinate.row][coordinate.column] = selectedRegionId
      setRegionGrid(nextGrid)
      return
    }

    const alreadyKnown = knownCats.some((cat) => sameCoordinate(cat, coordinate))
    if (alreadyKnown) {
      setKnownCats((current) =>
        current.filter((cat) => !sameCoordinate(cat, coordinate)),
      )
      setUserConfirmedCats((current) =>
        current.filter((cat) => !sameCoordinate(cat, coordinate)),
      )
    } else {
      setKnownCats((current) => [...current, coordinate])
      setUserConfirmedCats((current) => [...current, coordinate])
    }
  }

  const handleSolve = async () => {
    if (!regionGrid) return
    if (!regionValidation?.valid) {
      setWorkflowError(regionValidation?.errors.join(' ') ?? 'The region layout is invalid.')
      return
    }
    if (placementConflicts.size > 0) {
      setWorkflowError(placementErrors.join('. '))
      return
    }
    if (knownCats.length > regionGrid.length) {
      setWorkflowError(`A ${regionGrid.length}×${regionGrid.length} puzzle cannot have more than ${regionGrid.length} known cats.`)
      return
    }

    cancelRequest()
    const controller = new AbortController()
    requestControllerRef.current = controller
    setWorkflowError(null)
    setPhase('solving')

    try {
      const result = await solveCorrectedGrid(regionGrid, knownCats, controller.signal)
      setSolutions(result.solutions)
      setSelectedSolutionIndex(0)
      setMultipleSolutions(result.multiple_solutions)
      setPhase('solved')
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') return
      setWorkflowError(
        error instanceof ApiError
          ? error.message
          : 'The puzzle could not be solved. Please check the board and try again.',
      )
      setPhase('editing')
    } finally {
      if (requestControllerRef.current === controller) {
        requestControllerRef.current = null
      }
    }
  }

  const handleTryAnother = () => {
    cancelRequest()
    updateSelectedFile(null)
    resetResults()
    setPhase('idle')
    setUploadError(null)
  }

  const catConflictCount = placementConflicts.size
  const canEdit = phase === 'editing' || phase === 'solved'

  return (
    <div className="app-shell">
      <Header />

      <main className="page-content">
        <section className="hero-section" aria-labelledby="page-title">
          <div className="hero-copy">
            <h1 id="page-title">MeowDoku Solver</h1>
            <p className="hero-description">
              Upload a screenshot of your MeowDoku puzzle, review its colored
              regions, add any known cats, then solve the corrected board.
            </p>
            <div className="hero-note">
              <span className="note-icon" aria-hidden="true">◎</span>
              <span>Recognition and solving run through the backend</span>
            </div>
          </div>

          <div className="hero-art" aria-hidden="true">
            <div className="art-glow" />
            <div className="art-card">
              <div className="art-card-top">
                <span className="art-dot" />
                <span className="art-dot" />
                <span className="art-dot" />
                <span className="art-caption">a little logic</span>
              </div>
              <div className="art-grid">
                {Array.from({ length: 25 }, (_, index) => (
                  <span
                    className={`art-cell art-cell-${(index * 7 + Math.floor(index / 5)) % 5}`}
                    key={index}
                  >
                    {index === 6 || index === 18 ? '🐈' : ''}
                  </span>
                ))}
              </div>
              <div className="art-footer">
                <span className="art-check">✓</span>
                <span>Every cat has a place</span>
              </div>
            </div>
            <span className="art-sparkle sparkle-one">✳</span>
            <span className="art-sparkle sparkle-two">✦</span>
          </div>
        </section>

        <section className="workspace-card" aria-labelledby="upload-heading">
          <div className="workspace-heading">
            <div>
              <div className="section-kicker">STEP 01 <span>·</span> GET STARTED</div>
              <h2 id="upload-heading">Bring your puzzle</h2>
              <p>Upload a screenshot and let the solver detect its size, or select it manually.</p>
            </div>
            <label className="board-size-select">
              <span>BOARD SIZE</span>
              <select
                value={boardSize ?? 'auto'}
                onChange={(event) =>
                  handleBoardSizeChange(
                    event.target.value === 'auto' ? null : Number(event.target.value),
                  )
                }
                disabled={phase === 'recognizing' || phase === 'solving'}
              >
                <option value="auto">Auto-detect</option>
                {BOARD_SIZES.map((size) => (
                  <option key={size} value={size}>{size} × {size}</option>
                ))}
              </select>
            </label>
          </div>

          <ImageUpload
            selectedFile={selectedFile}
            previewUrl={previewUrl}
            error={uploadError}
            disabled={phase === 'recognizing' || phase === 'solving'}
            onFileSelected={handleFileSelected}
            onError={setUploadError}
            onRemove={handleTryAnother}
          />

          <div className="workspace-actions">
            <div className="privacy-hint">
              <svg viewBox="0 0 20 20" aria-hidden="true">
                <path d="M10 2.5 16 5v4.6c0 3.8-2.6 6.5-6 7.9-3.4-1.4-6-4.1-6-7.9V5l6-2.5Z" />
                <path d="m7.4 9.8 1.7 1.7 3.6-3.8" />
              </svg>
              <span>Sent to your configured backend for processing</span>
            </div>
            <button
              className="recognize-button"
              type="button"
              onClick={() => void handleRecognize()}
              disabled={!selectedFile || phase === 'recognizing' || phase === 'solving'}
            >
              {phase === 'recognizing' ? (
                <>
                  <span className="button-spinner" aria-hidden="true" />
                  Reading your puzzle
                </>
              ) : (
                <>
                  Recognize puzzle
                  <span className="button-arrow" aria-hidden="true">→</span>
                </>
              )}
            </button>
          </div>

          {phase === 'recognizing' && (
            <div className="processing-status" role="status" aria-live="polite">
              <span className="processing-pulse" />
              Finding the board and colored regions…
            </div>
          )}
        </section>

        {regionGrid && regionValidation && (
          <section className="results-section" aria-labelledby="results-heading">
            <div className="results-heading">
              <div>
                <div className="section-kicker">
                  STEP 02 <span>·</span> {phase === 'solved' ? 'YOUR RESULTS' : 'REVIEW & CORRECT'}
                </div>
                <h2 id="results-heading">
                  {phase === 'solved' ? 'Puzzle, meet solution.' : 'Check the recognized board.'}
                </h2>
              </div>
              <span className={`result-badge${phase === 'solved' ? '' : ' result-badge--review'}`}>
                <span /> {phase === 'solved' ? 'SOLUTION FOUND' : 'READY TO REVIEW'}
              </span>
            </div>

            {warnings.length > 0 && (
              <div className="recognition-warnings" role="status">
                <strong>Recognition notes</strong>
                <ul>{warnings.map((warning, index) => <li key={index}>{warning}</li>)}</ul>
              </div>
            )}

            <div className="results-layout">
              <div className="result-board-card">
                <div className="card-title-row">
                  <div>
                    <h3>Mapped board</h3>
                    <p>
                      {editMode === 'cats'
                        ? 'Click cells to add or remove known cats.'
                        : 'Choose a region color, then click cells to paint it.'}
                    </p>
                  </div>
                  <span className="board-size-label">
                    {regionGrid.length} × {regionGrid.length}
                  </span>
                </div>

                <div className="editor-toolbar" aria-label="Grid editing mode">
                  <button
                    className={editMode === 'cats' ? 'is-active' : ''}
                    type="button"
                    onClick={() => setEditMode('cats')}
                    disabled={!canEdit}
                  >
                    Cat clues
                  </button>
                  <button
                    className={editMode === 'regions' ? 'is-active' : ''}
                    type="button"
                    onClick={() => setEditMode('regions')}
                    disabled={!canEdit}
                  >
                    Paint regions
                  </button>
                  <button
                    className="reset-board-button"
                    type="button"
                    onClick={() => {
                      setKnownCats(detectedCats)
                      setUserConfirmedCats([])
                      setRegionGrid(recognizedRegionGrid)
                      setSolutions([])
                      setSelectedSolutionIndex(0)
                      setMultipleSolutions(null)
                      setWorkflowError(null)
                      setEditMode('cats')
                      setPhase('editing')
                    }}
                    disabled={!canEdit}
                  >
                    Reset edits
                  </button>
                </div>

                {editMode === 'regions' && (
                  <div className="region-palette" role="group" aria-label="Choose a region to paint">
                    <span>PAINT REGION</span>
                    <div className="region-palette-options">
                      {regionColors.map((color, regionId) => (
                        <button
                          aria-label={`Paint region ${regionId + 1}`}
                          aria-pressed={selectedRegionId === regionId}
                          className={selectedRegionId === regionId ? 'is-selected' : ''}
                          key={regionId}
                          onClick={() => setSelectedRegionId(regionId)}
                          style={{ backgroundColor: color }}
                          type="button"
                        >
                          R{String(regionId + 1).padStart(2, '0')}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                <PuzzleGrid
                  regionGrid={regionGrid}
                  regionColors={regionColors}
                  detectedCats={detectedCats}
                  knownCats={knownCats}
                  userConfirmedCats={userConfirmedCats}
                  uncertainCats={uncertainCats}
                  solutionCats={solution}
                  editMode={editMode}
                  conflicts={placementConflicts}
                  invalidRegionCells={regionValidation.invalidCells}
                  onCellPress={handleCellPress}
                />
                <div className="board-legend">
                  <span><i className="legend-cat">🐈</i> Detected clue</span>
                  <span><i className="legend-confirmed">🐈</i> User-confirmed</span>
                  <span><i className="legend-detected">×</i> Detected, removed</span>
                  <span><i className="legend-uncertain">?</i> Uncertain</span>
                  <span><i className="legend-solution">🐈</i> Solver placement</span>
                  <span><i className="legend-region" /> Colored region</span>
                </div>

                {(!regionValidation.valid || catConflictCount > 0) && (
                  <div className="validation-messages" role="alert">
                    {!regionValidation.valid && regionValidation.errors.map((message) => (
                      <p key={message}>{message}</p>
                    ))}
                    {placementErrors.map((message) => <p key={message}>{message}</p>)}
                  </div>
                )}
              </div>

              {phase === 'solved' ? (
                <SolutionDisplay
                  solutions={solutions}
                  selectedSolutionIndex={selectedSolutionIndex}
                  multipleSolutions={multipleSolutions}
                  confidenceScores={confidenceScores}
                  onSelectSolution={setSelectedSolutionIndex}
                  onTryAnother={handleTryAnother}
                />
              ) : (
                <aside className="solve-panel">
                  <span className="solution-kicker">READY WHEN YOU ARE</span>
                  <h3>Review, then solve</h3>
                  <p>
                    Add or remove known cats, or choose a region color and paint
                    over cells that were misclassified.
                  </p>
                  <div className="recognition-summary">
                    <span><strong>{detectedCats.length}</strong> detected cats</span>
                    <span><strong>{uncertainCats.length}</strong> uncertain cells</span>
                    <span><strong>{regionGrid.length}</strong> colored regions</span>
                  </div>
                  {workflowError && (
                    <p className="workflow-error" role="alert">{workflowError}</p>
                  )}
                  <button
                    className="recognize-button solve-button"
                    type="button"
                    onClick={() => void handleSolve()}
                    disabled={
                      phase === 'solving' ||
                      !regionValidation.valid ||
                      catConflictCount > 0 ||
                      knownCats.length > activeBoardSize
                    }
                  >
                    {phase === 'solving' ? (
                      <>
                        <span className="button-spinner" aria-hidden="true" />
                        Solving puzzle
                      </>
                    ) : (
                      <>Solve corrected grid <span className="button-arrow" aria-hidden="true">→</span></>
                    )}
                  </button>
                  {phase === 'solving' && (
                    <div className="processing-status" role="status" aria-live="polite">
                      <span className="processing-pulse" />
                      Searching for valid arrangements…
                    </div>
                  )}
                </aside>
              )}
            </div>
          </section>
        )}

        {workflowError && !regionGrid && (
          <p className="workflow-error workflow-error--standalone" role="alert">
            {workflowError}
          </p>
        )}

        {!regionGrid && (
          <section className="steps-strip" aria-label="How it works">
            <div className="step-item">
              <span className="step-number">01</span>
              <span><strong>Upload</strong><small>Choose a clear screenshot</small></span>
            </div>
            <span className="step-divider" aria-hidden="true" />
            <div className="step-item">
              <span className="step-number">02</span>
              <span><strong>Recognize</strong><small>Map the board and regions</small></span>
            </div>
            <span className="step-divider" aria-hidden="true" />
            <div className="step-item">
              <span className="step-number">03</span>
              <span><strong>Solve</strong><small>See a valid board solution</small></span>
            </div>
          </section>
        )}

        <footer className="page-footer">
          <span>MEOWDOKU <i>·</i> SOLVER</span>
        </footer>
      </main>
    </div>
  )
}

export default App
