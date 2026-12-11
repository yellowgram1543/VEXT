import { describe, it, expect, beforeEach } from 'vitest'
import { prisma } from '../src/lib/prisma'
import {
  isStageUnlocked,
  getNextStage,
  getTopicProgress,
  advanceStage,
  submitQuiz,
  StageLockedError,
} from '../src/lib/learning-engine'
import { QuizQuestion } from '../src/lib/quiz-grading'
import { StageType } from '@prisma/client'

if (!process.env.DATABASE_URL?.includes('test.db')) {
  throw new Error(
    `Refusing to run DB tests against non-test DATABASE_URL: "${process.env.DATABASE_URL ?? ''}"`
  )
}

const CHAPTER = 'test-chapter'
const QUESTIONS: QuizQuestion[] = [
  { id: 'q1', type: 'mcq', question: '', correctAnswer: 0, explanation: '', dimension: 'Theory' },
  { id: 'q2', type: 'mcq', question: '', correctAnswer: 1, explanation: '', dimension: 'Coding' },
]
const ALL_RIGHT = { q1: 0, q2: 1 }
const ALL_WRONG = { q1: 1, q2: 0 }

async function setStage(userId: string, stage: StageType) {
  await getTopicProgress(userId, CHAPTER)
  await prisma.progress.update({
    where: { userId_chapterId: { userId, chapterId: CHAPTER } },
    data: { highestStage: stage },
  })
}

describe('Learning Engine Logic', () => {
  let alice: { id: string }
  let bob: { id: string }

  beforeEach(async () => {
    await prisma.submission.deleteMany()
    await prisma.userMastery.deleteMany()
    await prisma.quizAttempt.deleteMany()
    await prisma.progress.deleteMany()
    await prisma.user.deleteMany()

    alice = await prisma.user.create({ data: { email: 'alice@example.com' } })
    bob = await prisma.user.create({ data: { email: 'bob@example.com' } })
  })

  describe('Pure Logic', () => {
    it('isStageUnlocked should return true for completed stages', () => {
      expect(isStageUnlocked(StageType.TEST, StageType.UNDERSTAND)).toBe(true)
      expect(isStageUnlocked(StageType.TEST, StageType.TEST)).toBe(true)
      expect(isStageUnlocked(StageType.TEST, StageType.APPLY)).toBe(false)
    })

    it('getNextStage should handle sequential unlocking', () => {
      expect(getNextStage(StageType.UNDERSTAND)).toBe(StageType.REINFORCE)
      expect(getNextStage(StageType.REINFORCE)).toBe(StageType.PRACTICE)
      expect(getNextStage(StageType.PRACTICE)).toBe(StageType.TEST)
    })

    it('getNextStage should only unlock APPLY if quiz score >= 0.8', () => {
      expect(getNextStage(StageType.TEST, 0.7)).toBe(StageType.TEST)
      expect(getNextStage(StageType.TEST, 0.8)).toBe(StageType.APPLY)
    })
  })

  describe('Database Transitions', () => {
    it('getTopicProgress initializes progress per user', async () => {
      const progress = await getTopicProgress(alice.id, CHAPTER)
      expect(progress.highestStage).toBe(StageType.UNDERSTAND)
      expect(progress.userId).toBe(alice.id)
    })

    it('advanceStage moves UNDERSTAND -> REINFORCE for that user only', async () => {
      await advanceStage(alice.id, CHAPTER, StageType.UNDERSTAND)
      expect((await getTopicProgress(alice.id, CHAPTER)).highestStage).toBe(StageType.REINFORCE)
      expect((await getTopicProgress(bob.id, CHAPTER)).highestStage).toBe(StageType.UNDERSTAND)
    })

    it('advanceStage refuses to skip ahead', async () => {
      await expect(advanceStage(alice.id, CHAPTER, StageType.PRACTICE)).rejects.toBeInstanceOf(StageLockedError)
    })

    it('advanceStage refuses TEST (the quiz must be graded)', async () => {
      await setStage(alice.id, StageType.TEST)
      await expect(advanceStage(alice.id, CHAPTER, StageType.TEST)).rejects.toBeInstanceOf(StageLockedError)
    })

    it('re-finishing an earlier stage changes nothing', async () => {
      await setStage(alice.id, StageType.TEST)
      const p = await advanceStage(alice.id, CHAPTER, StageType.UNDERSTAND)
      expect(p.highestStage).toBe(StageType.TEST)
    })

    it('submitQuiz grades on the server and unlocks APPLY on success', async () => {
      await setStage(alice.id, StageType.TEST)
      const r = await submitQuiz(alice.id, CHAPTER, QUESTIONS, ALL_RIGHT)
      expect(r.passed).toBe(true)
      expect((await getTopicProgress(alice.id, CHAPTER)).highestStage).toBe(StageType.APPLY)

      const attempt = await prisma.quizAttempt.findFirst({ where: { userId: alice.id, topicId: CHAPTER } })
      expect(attempt?.passed).toBe(true)
      const mastery = await prisma.userMastery.findUnique({ where: { userId: alice.id } })
      expect(mastery?.theoryScore).toBeGreaterThan(0)
    })

    it('submitQuiz does NOT unlock APPLY on failure', async () => {
      await setStage(alice.id, StageType.TEST)
      const r = await submitQuiz(alice.id, CHAPTER, QUESTIONS, ALL_WRONG)
      expect(r.passed).toBe(false)
      expect((await getTopicProgress(alice.id, CHAPTER)).highestStage).toBe(StageType.TEST)
    })

    it('submitQuiz is refused before the quiz is unlocked', async () => {
      await expect(submitQuiz(alice.id, CHAPTER, QUESTIONS, ALL_RIGHT)).rejects.toBeInstanceOf(StageLockedError)
    })

    it('UNLOCK_ALL=true bypasses stage-lock checks only when set', async () => {
      const prev = process.env.UNLOCK_ALL
      try {
        process.env.UNLOCK_ALL = 'false'
        await expect(submitQuiz(alice.id, CHAPTER, QUESTIONS, ALL_RIGHT)).rejects.toBeInstanceOf(StageLockedError)

        process.env.UNLOCK_ALL = 'true'
        const res = await submitQuiz(alice.id, CHAPTER, QUESTIONS, ALL_RIGHT)
        expect(res.passed).toBe(true)

        const advanced = await advanceStage(alice.id, CHAPTER, StageType.UNDERSTAND)
        expect(advanced.highestStage).toBe(StageType.APPLY)
      } finally {
        if (prev === undefined) delete process.env.UNLOCK_ALL
        else process.env.UNLOCK_ALL = prev
      }
    })
  })
})
