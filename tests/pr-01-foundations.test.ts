import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion, AnswerValue } from '../src/lib/quiz-grading'
import { checkBlockAnswer } from '../src/lib/block-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'
import { toPublicChapter } from '../src/lib/public-chapter'
import type { Topic } from '../src/types'

// A5.1 Probability Foundations. Generator and simulation assertions are checked by
// scripts/content/verify_chapter.py; this file checks chapter integration.
const FILE = path.join(__dirname, '../src/content/modules/probability/chapters/01-probability-foundations.json')
const raw = JSON.parse(fs.readFileSync(FILE, 'utf8'))
const questions = raw.stages.quiz.questions as QuizQuestion[]
const blocks = [...raw.stages.understand.blocks, ...raw.stages.reinforce.blocks]
const block = (id: string) => blocks.find((b) => b.id === id)

function rightAnswers(): Record<string, AnswerValue> {
  return Object.fromEntries(
    questions.map((q) => [
      q.id,
      q.type === 'interview' || q.type === 'scenario'
        ? (q.correctAnswer as string[]).map(() => true)
        : (q.correctAnswer as AnswerValue),
    ])
  )
}

describe('A5.1 Probability Foundations', () => {
  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(JSON.stringify(r.error.format(), null, 2))
    expect(r.success).toBe(true)
  })

  it('is registered in probability, with an Apply stage', () => {
    const ch = getLocalChapterBySlug('01-probability-foundations') as any
    expect(ch?._id).toBe('pr-foundations')
    expect(ch.apply?.milestones).toHaveLength(3)
    expect(ch.glossary.length).toBeGreaterThanOrEqual(6)
  })

  it('stated quiz answers score 100%', () => {
    expect(gradeQuiz(questions, rightAnswers())).toMatchObject({ score: 1, passed: true })
  })

  it('two wrong answers fail (below 80%)', () => {
    const r = gradeQuiz(questions, { ...rightAnswers(), q3: 0, q4: '999', q5: 0 })
    expect(r.passed).toBe(false)
  })

  it('numeric answers', () => {
    const q6 = questions.find((q) => q.id === 'q6')!
    for (const ok of ['1/3', '0.33', '0.333']) expect(gradeQuiz([q6], { q6: ok }).score).toBe(1)
    expect(gradeQuiz([q6], { q6: '0.5' }).score).toBe(0) // counted three faces instead of two
  })

  it('has the fields the block components read, so nothing renders as "missing"', () => {
    for (const b of blocks) {
      if (b.type === 'worked-example') expect(Array.isArray(b.data), b.id).toBe(true)
      if (b.type === 'pitfall') expect(b.meta?.misconception && b.meta?.correction, b.id).toBeTruthy()
      if (b.type === 'prediction-prompt') expect(b.data?.answer, b.id).toBeTruthy()
    }
  })

  it('graded blocks accept their own answers and reject wrong ones', () => {
    expect(checkBlockAnswer(block('u-qc'), 1).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc'), 0).correct).toBe(false)
    expect(checkBlockAnswer(block('r-spot'), 2).correct).toBe(true)
    expect(checkBlockAnswer(block('r-spot'), 1).correct).toBe(false)
  })

  it('sends no answers, solutions or tests to the browser', () => {
    const pubObj = toPublicChapter(getLocalChapterBySlug('01-probability-foundations') as unknown as Topic) as any
    delete pubObj.reinforce?.practices // reflection prompts reveal their solution on purpose
    const pub = JSON.stringify(pubObj)
    for (const secret of ['"correctAnswer"', '"solution"', '"tests"', '"errorLine"', '"correctPairs"', '"modelAnswer"']) {
      expect(pub, `public chapter leaks ${secret}`).not.toContain(secret)
    }
  })
})
