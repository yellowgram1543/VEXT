import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion, AnswerValue } from '../src/lib/quiz-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'
import { BLOCK_TYPES, VISUALIZER_LENSES } from '../src/content/registry-keys'

// A2.1 Norms: the reference example of a real chapter (see docs/CURRICULUM.md).
const raw = JSON.parse(fs.readFileSync(
  path.join(__dirname, '../src/content/modules/analytic-geometry/chapters/01-norms.json'), 'utf8'))

describe('A2.1 Norms chapter', () => {
  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(JSON.stringify(r.error.format(), null, 2))
    expect(r.success).toBe(true)
  })

  it('loads through the content loader with all stages filled', () => {
    const ch = getLocalChapterBySlug('01-norms') as any
    expect(ch?._id).toBe('ag-norms')
    expect(ch.understand.blocks.length).toBeGreaterThan(10)
    expect(ch.practice.exercises.map((e: any) => e.tab)).toEqual(
      expect.arrayContaining(['math', 'coding', 'concept']))
    expect(ch.apply.milestones).toHaveLength(3)
  })

  it('only uses block types and lenses the app can render', () => {
    const known: readonly string[] = BLOCK_TYPES
    const lenses: readonly string[] = VISUALIZER_LENSES
    const blocks = [...raw.stages.understand.blocks, ...raw.stages.reinforce.blocks]
    for (const b of blocks) {
      expect(known, `block ${b.id}`).toContain(b.type)
      if (b.type === 'visualizer') expect(lenses, `lens in ${b.id}`).toContain(b.data.lens)
    }
  })

  it('the stated answers score 100% on the quiz', () => {
    const qs = raw.stages.quiz.questions as QuizQuestion[]
    const answers: Record<string, AnswerValue> = Object.fromEntries(qs.map(q =>
      [q.id, q.type === 'interview' ? (q.correctAnswer as string[]).map(() => true) : (q.correctAnswer as AnswerValue)]))
    expect(gradeQuiz(qs, answers)).toMatchObject({ score: 1, passed: true })
  })
})
