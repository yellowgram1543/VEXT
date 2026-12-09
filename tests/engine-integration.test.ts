import { describe, it, expect, beforeEach } from 'vitest'
import { prisma } from '../src/lib/prisma'
import {
  evaluatePractice,
  submitQuiz,
  evaluateApply,
  markChapterComplete,
  getTopicProgress,
  StageLockedError,
} from '../src/lib/learning-engine'
import { QuizQuestion } from '../src/lib/quiz-grading'
import { StageType } from '@prisma/client'

if (!process.env.DATABASE_URL?.includes('test.db')) {
  throw new Error(
    `Refusing to run DB tests against non-test DATABASE_URL: "${process.env.DATABASE_URL ?? ''}"`
  )
}

const CHAPTER = 'integration-chapter'
const QUESTIONS: QuizQuestion[] = [
  { id: 'q1', type: 'mcq', question: '', correctAnswer: 2, explanation: '' },
]

describe('Learning Engine Integration', () => {
  let user: { id: string }

  beforeEach(async () => {
    await prisma.submission.deleteMany()
    await prisma.userMastery.deleteMany()
    await prisma.quizAttempt.deleteMany()
    await prisma.progress.deleteMany()
    await prisma.user.deleteMany()

    user = await prisma.user.create({ data: { email: 'test@example.com' } })
  })

  async function startAt(stage: StageType) {
    await getTopicProgress(user.id, CHAPTER)
    await prisma.progress.update({
      where: { userId_chapterId: { userId: user.id, chapterId: CHAPTER } },
      data: { highestStage: stage },
    })
  }

  it('should flow through PRACTICE -> TEST -> APPLY successfully', async () => {
    await startAt(StageType.PRACTICE)

    // 1. Practice (math) unlocks TEST
    const practiceResult = await evaluatePractice(user.id, CHAPTER, 'math', 'x + x', '2x')
    expect(practiceResult.success).toBe(true)
    expect((await getTopicProgress(user.id, CHAPTER)).highestStage).toBe(StageType.TEST)

    const submission = await prisma.submission.findFirst({
      where: { userId: user.id, topicId: CHAPTER, stage: StageType.PRACTICE },
    })
    expect(submission?.success).toBe(true)
    expect(submission?.content).toBe('x + x')

    // 2. Quiz, graded on the server
    const quiz = await submitQuiz(user.id, CHAPTER, QUESTIONS, { q1: 2 })
    expect(quiz.passed).toBe(true)
    expect((await getTopicProgress(user.id, CHAPTER)).highestStage).toBe(StageType.APPLY)

    // 3. Server-side Python is disabled by default; Apply completion marks the chapter complete
    const serverApplyResult = await evaluateApply(user.id, CHAPTER, 'print("hello world")')
    expect(serverApplyResult.success).toBe(false)
    expect(serverApplyResult.result).toBe('Server-side Python is disabled')

    await markChapterComplete(user.id, CHAPTER)
    expect((await getTopicProgress(user.id, CHAPTER)).completedAt).not.toBeNull()
  })

  it('should not advance PRACTICE if submission is incorrect', async () => {
    await startAt(StageType.PRACTICE)

    const practiceResult = await evaluatePractice(user.id, CHAPTER, 'math', 'x + y', '2x')
    expect(practiceResult.success).toBe(false)
    expect((await getTopicProgress(user.id, CHAPTER)).highestStage).toBe(StageType.PRACTICE)
  })

  it('should refuse APPLY before the quiz is passed', async () => {
    await startAt(StageType.TEST)
    await expect(evaluateApply(user.id, CHAPTER, 'print(1)')).rejects.toBeInstanceOf(StageLockedError)
  })
})
