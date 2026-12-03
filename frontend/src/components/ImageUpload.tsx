import { useRef, useState } from 'react'
import type { DragEvent, KeyboardEvent } from 'react'

const ACCEPTED_TYPES = new Set(['image/png', 'image/jpeg'])
const ACCEPTED_EXTENSIONS = /\.(png|jpe?g)$/i
const MAX_FILE_SIZE = 10 * 1024 * 1024

interface ImageUploadProps {
  selectedFile: File | null
  previewUrl: string | null
  error: string | null
  disabled?: boolean
  onFileSelected: (file: File) => void
  onError: (message: string) => void
  onRemove: () => void
}

function ImageUpload({
  selectedFile,
  previewUrl,
  error,
  disabled = false,
  onFileSelected,
  onError,
  onRemove,
}: ImageUploadProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [isDragging, setIsDragging] = useState(false)

  const acceptFile = async (file: File | undefined) => {
    if (!file) return
    const supportedType =
      ACCEPTED_TYPES.has(file.type) || ACCEPTED_EXTENSIONS.test(file.name)

    if (!supportedType) {
      onError('That file type is not supported. Choose a PNG, JPG, or JPEG image.')
      return
    }
    if (file.size > MAX_FILE_SIZE) {
      onError('This image is over 10 MB. Choose a smaller screenshot.')
      return
    }

    const objectUrl = URL.createObjectURL(file)
    const canDecode = await new Promise<boolean>((resolve) => {
      const image = new window.Image()
      image.onload = () => resolve(true)
      image.onerror = () => resolve(false)
      image.src = objectUrl
    })
    URL.revokeObjectURL(objectUrl)
    if (!canDecode) {
      onError('We couldn’t open this image. Try exporting the screenshot as PNG or JPG.')
      return
    }

    onFileSelected(file)
  }

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setIsDragging(false)
    if (disabled) return
    void acceptFile(event.dataTransfer.files[0])
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      inputRef.current?.click()
    }
  }

  return (
    <div className="upload-area">
      <input
        ref={inputRef}
        className="visually-hidden"
        id="puzzle-image"
        type="file"
        accept=".png,.jpg,.jpeg,image/png,image/jpeg"
        onChange={(event) => {
          void acceptFile(event.currentTarget.files?.[0])
          event.currentTarget.value = ''
        }}
        disabled={disabled}
        aria-label="Choose a puzzle image"
      />

      <div
        className={`drop-zone${isDragging ? ' is-dragging' : ''}${selectedFile ? ' has-file' : ''}`}
        role="button"
        tabIndex={disabled ? -1 : 0}
        aria-label={selectedFile ? 'Change puzzle image' : 'Choose or drop a puzzle image'}
        aria-describedby={
          error ? 'upload-error' : selectedFile ? 'file-description' : 'upload-hint'
        }
        onClick={() => !disabled && inputRef.current?.click()}
        onKeyDown={handleKeyDown}
        onDragEnter={(event) => {
          event.preventDefault()
          if (!disabled) setIsDragging(true)
        }}
        onDragOver={(event) => event.preventDefault()}
        onDragLeave={(event) => {
          const nextTarget = event.relatedTarget
          if (!(nextTarget instanceof Node) || !event.currentTarget.contains(nextTarget)) {
            setIsDragging(false)
          }
        }}
        onDrop={handleDrop}
      >
        {selectedFile && previewUrl ? (
          <div className="preview-content">
            <div className="preview-image-wrap">
              <img src={previewUrl} alt={`Preview of ${selectedFile.name}`} />
              <span className="preview-ready"><span /> IMAGE READY</span>
            </div>
            <div className="preview-meta">
              <div className="preview-file-icon" aria-hidden="true">▧</div>
              <div className="preview-file-copy">
                <strong title={selectedFile.name}>{selectedFile.name}</strong>
                <span id="file-description">
                  {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB · Ready to recognize
                </span>
              </div>
              <span className="preview-change">Change image</span>
            </div>
          </div>
        ) : (
          <div className="drop-empty">
            <span className="upload-icon" aria-hidden="true">
              <svg viewBox="0 0 48 48">
                <path d="M24 31V11m0 0-8 8m8-8 8 8" />
                <path d="M12 27v10a3 3 0 0 0 3 3h18a3 3 0 0 0 3-3V27" />
              </svg>
            </span>
            <strong>Drop your puzzle screenshot here</strong>
            <span className="upload-hint" id="upload-hint">
              or <span className="browse-link">browse files</span> from your device
            </span>
            <span className="upload-size-hint">PNG, JPG, or JPEG <i /> UP TO 10 MB</span>
          </div>
        )}
      </div>

      {selectedFile && (
        <button className="remove-upload" type="button" onClick={onRemove} disabled={disabled}>
          Remove image
        </button>
      )}
      {error && (
        <p className="upload-error" id="upload-error" role="alert">
          <span aria-hidden="true">!</span>
          {error}
        </p>
      )}
    </div>
  )
}

export default ImageUpload
