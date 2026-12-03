import type { GameType } from './types'

export const GAME_OPTIONS = [
  {
    id: 'meowdoku',
    label: 'MeowDoku',
    description: 'Place one cat in every row, column, and colored region without letting cats touch.',
  },
  {
    id: 'linkedin-queens',
    label: 'LinkedIn Queens',
    description: 'Place one queen in every row, column, and colored region without letting queens touch.',
  },
] satisfies ReadonlyArray<{
  id: GameType
  label: string
  description: string
}>
