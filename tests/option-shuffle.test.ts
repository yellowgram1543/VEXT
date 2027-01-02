import { describe, expect, it } from 'vitest'
import { getAllModules, getLocalChapterBySlug } from '../src/lib/content-loader'
import { getChapterContent } from '../src/lib/fs-utils'
import { optionOrder, shuffleBlockOptions, shuffleQuizQuestion } from '../src/lib/option-shuffle'
import { toPublicQuizQuestion } from '../src/lib/public-chapter'
import { checkCorrect, type QuizQuestion } from '../src/lib/quiz-grading'

const SINGLE = ['mcq', 'debugging', 'interpretation', 'model-selection', 'image-analysis']
type Concept = { id: string; options: string[]; correctAnswer: number; explanation?: string }
type Prediction = { id: string; type: string; data: { options?: string[]; answer: string } }

// Every chapter of the site, once as it's written in the file and once as the server loads it.
const chapters = getAllModules().flatMap((m) =>
  m.chapters.flatMap((c) => {
    const raw = getChapterContent(m.dirName, c.slug.current)
    const loaded = getLocalChapterBySlug(c.slug.current)
    return raw && loaded && loaded._id === c.id ? [{ id: c.id, stages: raw.stages as any, loaded }] : []
  })
)
const places = new Map<string, number[]>()
const count = (kind: string, place: number) => {
  const row = places.get(kind) ?? [0, 0, 0, 0, 0, 0]
  row[place] += 1
  places.set(kind, row)
}

describe('shuffled options', () => {
  it('finds all the chapters', () => expect(chapters.length).toBeGreaterThan(100))

  it('keeps the right answer right, in every quiz', () => {
    for (const { id, stages, loaded } of chapters) {
      const shown = loaded.quiz.questions as QuizQuestion[]
      ;((stages.quiz?.questions ?? []) as QuizQuestion[]).forEach((q, i) => {
        expect(shown[i].id).toBe(q.id)
        if (!SINGLE.includes(q.type)) return expect(shown[i]).toEqual(q)
        const right = q.options![q.correctAnswer as number]
        const where = shown[i].correctAnswer as number
        expect(shown[i].options![where], `${id} ${q.id}`).toBe(right)
        expect([...shown[i].options!].sort()).toEqual([...q.options!].sort())
        // What the learner sees and clicks is graded as right, and everything else as wrong.
        const page = toPublicQuizQuestion(shown[i], id)
        page.options!.forEach((text, k) => expect(checkCorrect(shown[i], k), `${id} ${q.id}`).toBe(text === right))
        if (q.options!.length === 4) count(q.type, where)
      })
    }
  })

  it('keeps the right answer right, in the concept tab', () => {
    for (const { id, stages, loaded } of chapters) {
      const shown = loaded.practice.exercises.filter((e) => e.tab === 'concept')
      ;((stages.practice?.tabs?.concept?.questions ?? []) as Concept[]).forEach((q, i) => {
        expect(shown[i].options![shown[i].correctAnswer!], `${id} ${q.id}`).toBe(q.options[q.correctAnswer])
        if (q.options.length === 4) count('concept', shown[i].correctAnswer!)
      })
    }
  })

  it('moves only the options of a prediction prompt', () => {
    for (const { stages, loaded } of chapters) {
      for (const stage of ['understand', 'reinforce'] as const) {
        ;((stages[stage]?.blocks ?? []) as Prediction[]).forEach((b, i) => {
          const shown = loaded[stage].blocks[i] as Prediction
          if (b.type !== 'prediction-prompt') return expect(shown).toEqual(b)
          expect({ ...shown.data, options: null }).toEqual({ ...b.data, options: null })
          expect([...(shown.data.options ?? [])].sort()).toEqual([...(b.data.options ?? [])].sort())
        })
      }
    }
  })

  it('spreads the right answers over all the places', () => {
    for (const kind of ['mcq', 'debugging', 'interpretation', 'concept']) {
      const row = places.get(kind)!.slice(0, 4)
      const total = row.reduce((a, b) => a + b, 0)
      for (const n of row) expect(n / total, `${kind}: ${row}`).toBeLessThan(0.4)
    }
  })

  it('gives the same order on every visit, and another one for another question', () => {
    const o = ['a', 'b', 'c', 'd']
    expect(optionOrder(o, 'x:q1')).toEqual(optionOrder(o, 'x:q1'))
    expect(new Set(Array.from({ length: 40 }, (_, i) => optionOrder(o, `x:q${i}`).join(''))).size).toBeGreaterThan(8)
  })

  it('leaves "None of them" at the end', () => {
    for (let i = 0; i < 30; i += 1) expect(optionOrder(['a', 'b', 'c', 'None of them'], `q${i}`)[3]).toBe(3)
  })

  it('does not change broken or other questions', () => {
    for (const q of [
      { id: 'q', type: 'mcq', options: ['a', 'b'], correctAnswer: 7 },
      { id: 'q', type: 'true-false', options: ['True', 'False'], correctAnswer: 0 },
      { id: 'q', type: 'multi-select', options: ['a', 'b'], correctAnswer: [0] },
      { id: 'q', type: 'numerical', correctAnswer: '3' },
    ]) expect(shuffleQuizQuestion(q, 'c')).toBe(q)
  })

  it('reaches prediction prompts inside a go-deeper block', () => {
    const inner = { id: 'p', type: 'prediction-prompt', data: { options: ['a', 'b', 'c'], answer: 'a' } }
    const outer = shuffleBlockOptions({ id: 'g', type: 'go-deeper', data: { blocks: [inner] } }, 'c') as any
    expect(outer.data.blocks[0].data.options).not.toEqual(['a', 'b', 'c'])
  })

  it('never explains a single-choice question by the place of an option', () => {
    const place = /\b(option|answer|choice) [A-D1-4]\b|\bthe (first|second|third|fourth|last) (option|answer|choice)\b|^The (first|second|third|fourth) has\b|[.,] the (third|fourth|last) has\b/i
    for (const { id, stages } of chapters) {
      const all = [...(stages.quiz?.questions ?? []), ...(stages.practice?.tabs?.concept?.questions ?? [])] as QuizQuestion[]
      for (const q of all) {
        if (typeof q.correctAnswer === 'number' && q.options) expect(q.explanation ?? '', `${id} ${q.id}`).not.toMatch(place)
      }
    }
  })
})
