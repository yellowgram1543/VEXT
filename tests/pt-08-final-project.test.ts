import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion, AnswerValue } from '../src/lib/quiz-grading'
import { checkBlockAnswer } from '../src/lib/block-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'
import { toPublicChapter } from '../src/lib/public-chapter'
import type { Topic } from '../src/types'

// C3.8 Final Project: Whom Should the Bank Call First?. The numbers and code are checked by
// scripts/content/verify_chapter.py; this file checks chapter integration.
const SLUG = '08-final-project'
const FILE = path.join(__dirname, `../src/content/modules/pytorch-practice/chapters/${SLUG}.json`)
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

describe("C3.8 Final Project: Whom Should the Bank Call First?", () => {
  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(JSON.stringify(r.error.format(), null, 2))
    expect(r.success).toBe(true)
  })

  it('is chapter 8 of pytorch-practice, with an Apply stage', () => {
    const config = JSON.parse(fs.readFileSync(path.join(path.dirname(FILE), '../config.json'), 'utf8'))
    expect(config.chapters[7]).toMatchObject({ id: 'pt-project', slug: SLUG })
    const ch = getLocalChapterBySlug(SLUG) as any
    expect(ch?._id).toBe('pt-project')
    expect(ch.apply?.milestones).toHaveLength(3)
    expect(ch.glossary.length).toBeGreaterThanOrEqual(6)
  })

  it('stated quiz answers score 100%', () => {
    expect(gradeQuiz(questions, rightAnswers())).toMatchObject({ score: 1, passed: true })
  })

  it('three wrong answers fail (below 80%)', () => {
    const r = gradeQuiz(questions, { ...rightAnswers(), q3: 0, q4: '99', q5: 0 })
    expect(r.passed).toBe(false)
  })

  it('graded blocks and numeric answers accept the right value and reject a wrong one', () => {
    const q6 = questions.find((q) => q.id === 'q6')!
    expect(gradeQuiz([q6], { q6: '5' }).score).toBe(1)
    expect(gradeQuiz([q6], { q6: '6.0' }).score).toBe(0)
    expect(checkBlockAnswer(block('u-qc-chance'), '72').correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-chance'), '73.0').correct).toBe(false)
    expect(checkBlockAnswer(block('r-spot'), 2).correct).toBe(true)
    expect(checkBlockAnswer(block('r-spot'), 1).correct).toBe(false)
  })

  it('sends no answers, solutions or tests to the browser', () => {
    const pubObj = toPublicChapter(getLocalChapterBySlug(SLUG) as unknown as Topic) as any
    delete pubObj.reinforce?.practices // reflection prompts reveal their solution on purpose
    const pub = JSON.stringify(pubObj)
    for (const secret of ['"correctAnswer"', '"solution"', '"tests"', '"errorLine"', '"correctPairs"', '"modelAnswer"']) {
      expect(pub, `public chapter leaks ${secret}`).not.toContain(secret)
    }
  })
})
