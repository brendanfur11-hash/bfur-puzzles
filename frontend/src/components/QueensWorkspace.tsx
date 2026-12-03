import { useEffect, useMemo, useRef, useState } from 'react'
import type { CellCoordinate, GridEditMode, RegionGrid } from '../types'
import { findPlacementConflicts, validateRegionGrid } from '../gridValidation'
import { ApiError } from '../services/apiClient'
import {
  recognizeQueensPuzzle,
  solveQueensGrid,
} from '../services/queensApi'
import ImageUpload from './ImageUpload'
import PuzzleGrid from './PuzzleGrid'
import SolutionDisplay from './SolutionDisplay'

type QueensPhase = 'idle' | 'recognizing' | 'editing' | 'solving' | 'solved'

const BOARD_SIZES = [4, 5, 6, 7, 8, 9, 10, 11, 12]
const DEFAULT_REGION_COLORS = [
  '#d8d0fc', '#bfe8df', '#f7d8bd', '#d9e8ff',
  '#f4d0e6', '#f2e3a9', '#c6d9bb', '#efc3b9',
  '#c2d4eb', '#e5c7f1', '#d8e7c2', '#f0d1cb',
]

function sameCoordinate(first: CellCoordinate, second: CellCoordinate) {
  return first.row === second.row && first.column === second.column
}

function createManualGrid(size: number): RegionGrid {
  return Array.from({ length: size }, (_, row) =>
    Array.from({ length: size }, () => row),
  )
}

function describeConflicts(
  conflicts: ReturnType<typeof findPlacementConflicts>,
) {
  return [...conflicts.entries()].map(([key, types]) => {
    const [row, column] = key.split(',').map(Number)
    const issues = [...types].map((type) => {
      switch (type) {
        case 'duplicate': return 'duplicate queen placement'
        case 'row': return 'more than one queen in a row'
        case 'column': return 'more than one queen in a column'
        case 'region': return 'more than one queen in a region'
        case 'touching': return 'queens are touching'
        case 'outside-board': return 'queen is outside the board'
      }
    })
    return `Row ${row + 1}, column ${column + 1}: ${issues.join(', ')}`
  }).filter((message, index, list) => list.indexOf(message) === index)
}

function QueensWorkspace() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [boardSize, setBoardSize] = useState<number | null>(null)
  const [phase, setPhase] = useState<QueensPhase>('idle')
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [workflowError, setWorkflowError] = useState<string | null>(null)
  const [regionGrid, setRegionGrid] = useState<RegionGrid | null>(null)
  const [recognizedRegionGrid, setRecognizedRegionGrid] = useState<RegionGrid | null>(null)
  const [regionColors, setRegionColors] = useState<string[]>([])
  const [regionConfidences, setRegionConfidences] = useState<number[][]>([])
  const [recognizedRegionConfidences, setRecognizedRegionConfidences] = useState<number[][]>([])
  const [uncertainRegions, setUncertainRegions] = useState<CellCoordinate[]>([])
  const [recognizedUncertainRegions, setRecognizedUncertainRegions] = useState<CellCoordinate[]>([])
  const [detectedQueens, setDetectedQueens] = useState<CellCoordinate[]>([])
  const [fixedQueens, setFixedQueens] = useState<CellCoordinate[]>([])
  const [queenConfidences, setQueenConfidences] = useState<
    { row: number; column: number; confidence: number }[]
  >([])
  const [uncertainQueens, setUncertainQueens] = useState<CellCoordinate[]>([])
  const [warnings, setWarnings] = useState<string[]>([])
  const [debugVisualization, setDebugVisualization] = useState<string | null>(null)
  const [selectedRegionId, setSelectedRegionId] = useState(0)
  const [editMode, setEditMode] = useState<GridEditMode>('queens')
  const [solutions, setSolutions] = useState<CellCoordinate[][]>([])
  const [selectedSolutionIndex, setSelectedSolutionIndex] = useState(0)
  const [multipleSolutions, setMultipleSolutions] = useState<boolean | null>(null)
  const [searchLimited, setSearchLimited] = useState(false)
  const previewUrlRef = useRef<string | null>(null)
  const requestControllerRef = useRef<AbortController | null>(null)

  const resetBoard = () => {
    setRegionGrid(null)
    setRecognizedRegionGrid(null)
    setRegionColors([])
    setRegionConfidences([])
    setRecognizedRegionConfidences([])
    setUncertainRegions([])
    setRecognizedUncertainRegions([])
    setDetectedQueens([])
    setFixedQueens([])
    setQueenConfidences([])
    setUncertainQueens([])
    setWarnings([])
    setDebugVisualization(null)
    setSolutions([])
    setSelectedSolutionIndex(0)
    setMultipleSolutions(null)
    setSearchLimited(false)
    setWorkflowError(null)
    setEditMode('queens')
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

  const handleFileSelected = (file: File) => {
    cancelRequest()
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    previewUrlRef.current = URL.createObjectURL(file)
    setPreviewUrl(previewUrlRef.current)
    setSelectedFile(file)
    resetBoard()
    setUploadError(null)
    setPhase('idle')
  }

  const handleTryAnother = () => {
    cancelRequest()
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    previewUrlRef.current = null
    setPreviewUrl(null)
    setSelectedFile(null)
    resetBoard()
    setPhase('idle')
    setUploadError(null)
  }

  const handleBoardSizeChange = (nextSize: number | null) => {
    setBoardSize(nextSize)
    if (regionGrid) {
      resetBoard()
      setPhase('idle')
    }
  }

  const handleRecognize = async () => {
    if (!selectedFile) {
      setUploadError('Choose a Queens screenshot before starting recognition.')
      return
    }
    cancelRequest()
    const controller = new AbortController()
    requestControllerRef.current = controller
    setUploadError(null)
    setWorkflowError(null)
    resetBoard()
    setPhase('recognizing')

    try {
      const result = await recognizeQueensPuzzle(
        selectedFile,
        boardSize,
        controller.signal,
      )
      setBoardSize(result.board_size)
      setRegionGrid(result.recognized_grid)
      setRecognizedRegionGrid(result.recognized_grid)
      setRegionColors(result.region_colors)
      setRegionConfidences(result.region_confidences)
      setRecognizedRegionConfidences(result.region_confidences)
      setUncertainRegions(result.uncertain_regions)
      setRecognizedUncertainRegions(result.uncertain_regions)
      setDetectedQueens(result.detected_queens)
      setFixedQueens(result.detected_queens)
      setQueenConfidences(result.queen_confidences)
      setUncertainQueens(result.uncertain_queens)
      setWarnings(result.warnings)
      setDebugVisualization(result.debug_visualization)
      setPhase('editing')
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') return
      setWorkflowError(
        error instanceof ApiError
          ? error.message
          : 'Queens recognition failed. Please try again or create a manual board.',
      )
      setPhase('idle')
    } finally {
      if (requestControllerRef.current === controller) {
        requestControllerRef.current = null
      }
    }
  }

  const handleStartManual = () => {
    cancelRequest()
    const size = boardSize ?? 8
    const grid = createManualGrid(size)
    setBoardSize(size)
    setRegionGrid(grid)
    setRecognizedRegionGrid(grid)
    setRegionColors(DEFAULT_REGION_COLORS.slice(0, size))
    setRegionConfidences([])
    setRecognizedRegionConfidences([])
    setUncertainRegions([])
    setRecognizedUncertainRegions([])
    setDetectedQueens([])
    setFixedQueens([])
    setQueenConfidences([])
    setUncertainQueens([])
    setWarnings([])
    setDebugVisualization(null)
    setSolutions([])
    setSelectedSolutionIndex(0)
    setMultipleSolutions(null)
    setSearchLimited(false)
    setWorkflowError(null)
    setSelectedRegionId(0)
    setEditMode('regions')
    setPhase('editing')
  }

  const regionValidation = useMemo(
    () => regionGrid ? validateRegionGrid(regionGrid) : null,
    [regionGrid],
  )
  const placementConflicts = useMemo(
    () => regionGrid ? findPlacementConflicts(regionGrid, fixedQueens) : new Map(),
    [regionGrid, fixedQueens],
  )
  const placementErrors = useMemo(
    () => describeConflicts(placementConflicts),
    [placementConflicts],
  )
  const solution = solutions[selectedSolutionIndex] ?? []
  const canEdit = phase === 'editing' || phase === 'solved'
  const uncertainRegionKeys = new Set(
    uncertainRegions.map(({ row, column }) => `${row},${column}`),
  )
  const invalidRegionCells = new Set([
    ...(regionValidation?.invalidCells ?? []),
    ...uncertainRegionKeys,
  ])
  const activeRegionColors = regionColors.length
    ? regionColors
    : DEFAULT_REGION_COLORS.slice(0, regionGrid?.length ?? 0)

  const handleCellPress = (coordinate: CellCoordinate) => {
    if (!regionGrid || !canEdit) return
    setWorkflowError(null)
    setSolutions([])
    setSelectedSolutionIndex(0)
    setMultipleSolutions(null)
    setSearchLimited(false)
    setPhase('editing')

    if (editMode === 'regions') {
      const nextGrid = regionGrid.map((row) => [...row])
      nextGrid[coordinate.row][coordinate.column] = selectedRegionId
      setRegionGrid(nextGrid)
      setRegionConfidences([])
      setUncertainRegions([])
      return
    }

    if (fixedQueens.some((queen) => sameCoordinate(queen, coordinate))) {
      setFixedQueens((current) =>
        current.filter((queen) => !sameCoordinate(queen, coordinate)),
      )
    } else {
      setFixedQueens((current) => [...current, coordinate])
    }
  }

  const handleResetEdits = () => {
    if (!recognizedRegionGrid) return
    setRegionGrid(recognizedRegionGrid)
    setRegionConfidences(recognizedRegionConfidences)
    setUncertainRegions(recognizedUncertainRegions)
    setFixedQueens(detectedQueens)
    setSolutions([])
    setSelectedSolutionIndex(0)
    setMultipleSolutions(null)
    setSearchLimited(false)
    setWorkflowError(null)
    setEditMode('queens')
    setPhase('editing')
  }

  const handleSolve = async () => {
    if (!regionGrid) return
    if (!regionValidation?.valid) {
      setWorkflowError(
        regionValidation?.errors.join(' ') ?? 'The region layout is invalid.',
      )
      return
    }
    if (placementConflicts.size > 0) {
      setWorkflowError(placementErrors.join('. '))
      return
    }

    cancelRequest()
    const controller = new AbortController()
    requestControllerRef.current = controller
    setWorkflowError(null)
    setPhase('solving')
    try {
      const result = await solveQueensGrid(
        regionGrid.length,
        regionGrid,
        fixedQueens,
        10,
        controller.signal,
      )
      if (!result.solutions.length) {
        setWorkflowError(result.message)
        setPhase('editing')
        return
      }
      setSolutions(result.solutions)
      setSelectedSolutionIndex(0)
      setMultipleSolutions(result.multiple_solutions)
      setSearchLimited(result.limited)
      setPhase('solved')
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') return
      setWorkflowError(
        error instanceof ApiError
          ? error.message
          : 'The Queens puzzle could not be solved. Check the board and try again.',
      )
      setPhase('editing')
    } finally {
      if (requestControllerRef.current === controller) {
        requestControllerRef.current = null
      }
    }
  }

  const isBusy = phase === 'recognizing' || phase === 'solving'

  return (
    <>
      <section className="hero-section" aria-labelledby="queens-title">
        <div className="hero-copy">
          <h1 id="queens-title">LinkedIn Queens</h1>
          <p className="hero-description">
            Upload a puzzle screenshot or create a board manually. Review the
            colored regions, mark any fixed queens, and solve the corrected grid.
          </p>
        </div>
      </section>

      <section className="workspace-card" aria-labelledby="queens-upload-heading">
        <div className="workspace-heading">
          <div>
            <div className="section-kicker">STEP 01 <span>·</span> GET STARTED</div>
            <h2 id="queens-upload-heading">Set Up Your Board</h2>
            <p>Region colors are detected from screenshots; queen clues can be entered manually.</p>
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
              disabled={isBusy}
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
          disabled={isBusy}
          onFileSelected={handleFileSelected}
          onError={setUploadError}
          onRemove={handleTryAnother}
        />

        <div className="workspace-actions queens-setup-actions">
          <button
            className="recognize-button"
            type="button"
            onClick={() => void handleRecognize()}
            disabled={!selectedFile || isBusy}
          >
            {phase === 'recognizing' ? (
              <>
                <span className="button-spinner" aria-hidden="true" />
                Reading your board
              </>
            ) : (
              <>Recognize screenshot <span className="button-arrow" aria-hidden="true">→</span></>
            )}
          </button>
          <button
            className="secondary-button"
            type="button"
            onClick={handleStartManual}
            disabled={isBusy}
          >
            Enter regions manually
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
        <section className="results-section" aria-labelledby="queens-results-heading">
          <div className="results-heading">
            <div>
              <div className="section-kicker">
                {phase === 'solved' ? 'STEP 03' : 'STEP 02'}{' '}
                <span>·</span> {phase === 'solved' ? 'Solver' : 'REVIEW & CORRECT'}
              </div>
              <h2 id="queens-results-heading">
                {phase === 'solved' ? 'Results' : 'Check the recognized board.'}
              </h2>
            </div>
            <span className={`result-badge${phase === 'solved' ? '' : ' result-badge--review'}`}>
              <span /> {phase === 'solved' ? 'SOLUTION FOUND' : 'READY TO REVIEW'}
            </span>
          </div>

          {warnings.length > 0 && (
            <div className="recognition-warnings" role="status">
              <strong>Queens recognition status</strong>
              <ul>{warnings.map((warning, index) => <li key={index}>{warning}</li>)}</ul>
            </div>
          )}

          {debugVisualization && (
            <details className="debug-preview">
              <summary>View recognition debug image</summary>
              <img src={debugVisualization} alt="Annotated Queens region detection" />
            </details>
          )}

          <div className="results-layout">
            <div className="result-board-card">
              <div className="card-title-row">
                <div>
                  <h3>Board</h3>
                  <p>
                    {editMode === 'regions'
                      ? 'Choose a region color, then click cells to paint it.'
                      : 'Click cells to add or remove fixed queens.'}
                  </p>
                </div>
                <span className="board-size-label">
                  {regionGrid.length} × {regionGrid.length}
                </span>
              </div>

              <div className="editor-toolbar" aria-label="Grid editing mode">
                <button
                  className={editMode === 'queens' ? 'is-active' : ''}
                  type="button"
                  onClick={() => setEditMode('queens')}
                  disabled={!canEdit}
                >
                  Queens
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
                  onClick={handleResetEdits}
                  disabled={!canEdit}
                >
                  Reset edits
                </button>
              </div>

              {editMode === 'regions' && (
                <div className="region-palette" role="group" aria-label="Choose a region to paint">
                  <div className="region-palette-options">
                    {activeRegionColors.map((color, regionId) => (
                      <button
                        aria-label={`Choose color for region ${regionId + 1}`}
                        aria-pressed={selectedRegionId === regionId}
                        className={selectedRegionId === regionId ? 'is-selected' : ''}
                        key={regionId}
                        onClick={() => setSelectedRegionId(regionId)}
                        style={{ backgroundColor: color }}
                        type="button"
                      />
                    ))}
                  </div>
                </div>
              )}

              <PuzzleGrid
                gameType="linkedin-queens"
                regionGrid={regionGrid}
                regionColors={activeRegionColors}
                recognizedPieces={detectedQueens}
                fixedPieces={fixedQueens}
                userConfirmedPieces={[]}
                uncertainPieces={uncertainQueens}
                solutionPieces={solution}
                regionConfidences={regionConfidences}
                pieceConfidences={queenConfidences}
                editMode={editMode}
                conflicts={placementConflicts}
                invalidRegionCells={invalidRegionCells}
                onCellPress={handleCellPress}
              />
              <div className="board-legend">
                <span><i className="legend-queen">♛</i> Fixed queen</span>
                <span><i className="legend-queen legend-queen--solution">♛</i> Solver placement</span>
                {uncertainRegions.length > 0 && (
                  <span><i className="legend-region-uncertain" /> Review region color</span>
                )}
              </div>

              {(!regionValidation.valid || placementConflicts.size > 0) && (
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
                gameType="linkedin-queens"
                solutions={solutions}
                selectedSolutionIndex={selectedSolutionIndex}
                multipleSolutions={multipleSolutions}
                limited={searchLimited}
                onSelectSolution={setSelectedSolutionIndex}
                onTryAnother={handleTryAnother}
              />
            ) : (
              <aside className="solve-panel">
                <span className="solution-kicker">READY WHEN YOU ARE</span>
                <h3>Review, then solve</h3>
                <p>
                  Correct the region colors and mark any pre-placed queens.
                  The solver will return up to ten valid arrangements.
                </p>
                <div className="recognition-summary">
                  <span><strong>{fixedQueens.length}</strong> fixed queens</span>
                  <span><strong>{uncertainRegions.length}</strong> region cells to review</span>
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
                    placementConflicts.size > 0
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
        <section className="steps-strip" aria-label="How LinkedIn Queens solving works">
          <div className="step-item">
            <span className="step-number">01</span>
            <span><strong>Set up</strong><small>Upload or build a board</small></span>
          </div>
          <span className="step-divider" aria-hidden="true" />
          <div className="step-item">
            <span className="step-number">02</span>
            <span><strong>Review</strong><small>Correct regions and queens</small></span>
          </div>
          <span className="step-divider" aria-hidden="true" />
          <div className="step-item">
            <span className="step-number">03</span>
            <span><strong>Solve</strong><small>Compare valid arrangements</small></span>
          </div>
        </section>
      )}
    </>
  )
}

export default QueensWorkspace
