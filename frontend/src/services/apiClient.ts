const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  (import.meta.env.DEV ? 'http://localhost:8000' : '')

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

export async function requestJson<T>(
  path: string,
  init: RequestInit,
  gameName: string,
): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init)
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new ApiError(
      import.meta.env.DEV
        ? `Could not reach the ${gameName} backend. Check that it is running at localhost:8000.`
        : `Could not reach the ${gameName} backend. Check your connection and try again.`,
      0,
    )
  }

  let body: unknown
  try {
    body = await response.json()
  } catch {
    throw new ApiError(
      response.ok
        ? 'The backend returned an unreadable response.'
        : `The request failed with status ${response.status}.`,
      response.status,
    )
  }

  if (!response.ok) {
    const detail =
      typeof body === 'object' && body !== null && 'detail' in body
        ? body.detail
        : undefined
    const message =
      typeof detail === 'string'
        ? detail
        : Array.isArray(detail)
          ? detail
              .map((item) =>
                typeof item === 'object' &&
                item !== null &&
                'msg' in item &&
                typeof item.msg === 'string'
                  ? item.msg
                  : 'Invalid request.',
              )
              .join(' ')
          : `The request failed with status ${response.status}.`
    throw new ApiError(message, response.status)
  }

  return body as T
}
