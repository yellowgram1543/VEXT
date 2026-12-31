import { simplify } from 'mathjs';
import {
  compareNumericWithTolerance,
  DEFAULT_NUMERICAL_TOLERANCE,
} from '@/lib/quiz-grading';

/**
 * Shared client + server grading and deterministic shuffling for interactive
 * Understand/Reinforce teaching blocks (C0.7).
 * Keep this file free of server-only imports.
 */

export interface BlockLike {
  id?: string;
  type?: string;
  data?: unknown;
  [key: string]: unknown;
}

export interface BlockCheckResult {
  correct: boolean;
  explanation?: string;
  reveal?: unknown;
  /** True for non-graded self-check blocks (explain-back, prediction-prompt) that reveal immediately on valid submission. */
  alwaysReveal?: boolean;
}

/** Compares two number lists by value, so that "[-1, 0, 1]" and "[-1.0, 0.0, 1.0]" count as the same answer. */
function numericListMatch(given: unknown, expected: unknown, tolerance?: number): boolean {
  const parse = (v: unknown): string[] | null => {
    const inner = typeof v === 'string' ? /^\s*\[([^[\]]+)\]\s*$/.exec(v) : null;
    return inner ? inner[1].split(',').map((s) => s.trim()) : null;
  };
  const a = parse(given);
  const b = parse(expected);
  return (
    a !== null &&
    b !== null &&
    a.length === b.length &&
    a.every((x, i) => compareNumericWithTolerance(x, b[i], tolerance))
  );
}

export interface CheckBlockOptions {
  /** Whether drag-order / matching inputs use shuffled public indices (default true). */
  shuffled?: boolean;
}

/** Deterministic FNV-1a 32-bit string hash. */
export function hashSeed(seed: string): number {
  let h = 2166136261;
  for (let i = 0; i < seed.length; i += 1) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Returns a deterministic permutation `perm` of `0..length-1` seeded by `seed`,
 * where `publicItems[i] = originalItems[perm[i]]`.
 * Guarantees a non-identity shuffle whenever `length > 1` so items aren't accidentally
 * presented in their exact original order.
 */
export function seededShufflePermutation(length: number, seed: string): number[] {
  const perm = Array.from({ length }, (_, i) => i);
  if (length <= 1) return perm;

  const rand = mulberry32(hashSeed(seed));
  for (let i = length - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [perm[i], perm[j]] = [perm[j], perm[i]];
  }

  // Avoid trivial identity permutation for small arrays
  if (perm.every((v, idx) => v === idx)) {
    [perm[0], perm[length - 1]] = [perm[length - 1], perm[0]];
  }
  return perm;
}

export function applyPermutation<T>(items: T[], perm: number[]): T[] {
  return perm.map((origIdx) => items[origIdx]);
}

function asRecord(val: unknown): Record<string, unknown> {
  return val && typeof val === 'object' && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : {};
}

export function compareMatrices(
  given: unknown,
  expected: unknown,
  tolerance: number = DEFAULT_NUMERICAL_TOLERANCE
): boolean {
  if (!Array.isArray(given) || !Array.isArray(expected) || expected.length === 0) return false;
  if (given.length !== expected.length) return false;

  for (let r = 0; r < expected.length; r += 1) {
    const gRow = given[r];
    const eRow = expected[r];
    if (!Array.isArray(gRow) || !Array.isArray(eRow) || gRow.length !== eRow.length) {
      return false;
    }
    for (let c = 0; c < eRow.length; c += 1) {
      const gCell = gRow[c];
      const eCell = eRow[c];
      if (
        (typeof gCell !== 'number' && typeof gCell !== 'string') ||
        (typeof eCell !== 'number' && typeof eCell !== 'string')
      ) {
        return false;
      }
      if (!compareNumericWithTolerance(gCell, eCell, tolerance)) {
        return false;
      }
    }
  }
  return true;
}

function compareExpression(given: unknown, expected: unknown): boolean {
  if (typeof given !== 'string' || typeof expected !== 'string') return false;
  const gTrim = given.trim();
  const eTrim = expected.trim();
  if (!gTrim || !eTrim) return false;
  if (gTrim === eTrim) return true;
  if (compareNumericWithTolerance(gTrim, eTrim, DEFAULT_NUMERICAL_TOLERANCE)) return true;
  try {
    const diff = simplify(`(${gTrim}) - (${eTrim})`).toString().replace(/\s+/g, '');
    return diff === '0';
  } catch {
    return false;
  }
}

function parseShapeInput(raw: unknown): number[] | null {
  if (Array.isArray(raw)) {
    const nums = raw.map((v) => Number(v));
    return nums.every((n) => Number.isInteger(n) && n > 0) ? nums : null;
  }
  if (typeof raw === 'string') {
    const cleaned = raw.trim().replace(/^[\[(]|[\])]$/g, '');
    if (!cleaned) return null;
    const parts = cleaned.split(/[\s,x×]+/).filter(Boolean);
    const nums = parts.map((p) => Number(p));
    return nums.length > 0 && nums.every((n) => Number.isInteger(n) && n > 0) ? nums : null;
  }
  return null;
}

function checkFormatValue(
  format: string,
  given: unknown,
  expected: unknown,
  tolerance?: number
): boolean {
  const tol = tolerance ?? DEFAULT_NUMERICAL_TOLERANCE;
  switch (format) {
    case 'numeric':
      if (typeof given !== 'string' && typeof given !== 'number') return false;
      if (typeof expected !== 'string' && typeof expected !== 'number') return false;
      return compareNumericWithTolerance(given, expected, tol);
    case 'choice': {
      const n = typeof given === 'number' ? given : Number(given);
      return Number.isInteger(n) && n === expected;
    }
    case 'multi': {
      if (!Array.isArray(given) || !Array.isArray(expected)) return false;
      const gSet = Array.from(new Set(given.map((v) => Number(v)))).sort((a, b) => a - b);
      const eSet = Array.from(new Set(expected.map((v) => Number(v)))).sort((a, b) => a - b);
      if (gSet.length !== eSet.length || gSet.some((n) => !Number.isInteger(n))) return false;
      return gSet.every((v, i) => v === eSet[i]);
    }
    case 'matrix':
      return compareMatrices(given, expected, tol);
    case 'expression':
      return compareExpression(given, expected);
    default:
      return given === expected;
  }
}

/**
 * Grades a learner's submission against a server-side block definition.
 */
export function checkBlockAnswer(
  block: BlockLike,
  value: unknown,
  options: CheckBlockOptions = {}
): BlockCheckResult {
  const shuffled = options.shuffled !== false;
  const data = asRecord(block.data);
  const explanation = typeof data.explanation === 'string' ? data.explanation : undefined;

  switch (block.type) {
    case 'quick-check': {
      const format = typeof data.format === 'string' ? data.format : 'numeric';
      const tol = typeof data.tolerance === 'number' ? data.tolerance : undefined;
      const correct = checkFormatValue(format, value, data.answer, tol);
      return { correct, explanation, reveal: data.answer };
    }

    case 'fill-step': {
      const steps = Array.isArray(data.steps) ? data.steps.map(asRecord) : [];
      const submitted = asRecord(value);

      // Support either { stepIndex: 2, answer: "49" } or { "2": "49", ... }
      const entries: Array<[number, unknown]> = [];
      if (typeof submitted.stepIndex === 'number' && 'answer' in submitted) {
        entries.push([submitted.stepIndex, submitted.answer]);
      } else {
        for (const [k, v] of Object.entries(submitted)) {
          const idx = Number(k);
          if (Number.isInteger(idx) && idx >= 0) {
            entries.push([idx, v]);
          }
        }
      }

      if (entries.length === 0) {
        return { correct: false, explanation };
      }

      const revealMap: Record<number, unknown> = {};
      let allCorrect = true;
      for (const [idx, ans] of entries) {
        const step = steps[idx];
        if (!step || !step.blank) {
          allCorrect = false;
          continue;
        }
        const fmt = typeof step.format === 'string' ? step.format : 'numeric';
        const tol = typeof step.tolerance === 'number' ? step.tolerance : undefined;
        revealMap[idx] = step.answer;
        if (!checkFormatValue(fmt, ans, step.answer, tol)) {
          allCorrect = false;
        }
      }

      return {
        correct: allCorrect,
        explanation,
        reveal: entries.length === 1 ? revealMap[entries[0][0]] : revealMap,
      };
    }

    case 'spot-the-error': {
      const lineIdx = typeof value === 'number' ? value : Number(value);
      const expectedLine = typeof data.errorLine === 'number' ? data.errorLine : -1;
      const correct = Number.isInteger(lineIdx) && lineIdx === expectedLine;
      return { correct, explanation, reveal: expectedLine };
    }

    case 'drag-order': {
      const items = Array.isArray(data.items) ? data.items : [];
      const correctOrder = Array.isArray(data.correctOrder)
        ? (data.correctOrder as number[])
        : [];
      const perm = shuffled
        ? seededShufflePermutation(items.length, String(block.id || 'drag-order'))
        : items.map((_, i) => i);

      const publicCorrectOrder = correctOrder.map((origIdx) => perm.indexOf(origIdx));

      if (!Array.isArray(value) || value.length !== correctOrder.length) {
        return { correct: false, explanation, reveal: publicCorrectOrder };
      }

      const mapped = value.map((v) => {
        const idx = Number(v);
        return Number.isInteger(idx) && idx >= 0 && idx < perm.length ? perm[idx] : -1;
      });
      const correct = mapped.every((origIdx, pos) => origIdx === correctOrder[pos]);
      return { correct, explanation, reveal: publicCorrectOrder };
    }

    case 'matching': {
      const right = Array.isArray(data.right) ? data.right : [];
      const correctPairs = Array.isArray(data.correctPairs)
        ? (data.correctPairs as Array<[number, number]>)
        : [];
      const perm = shuffled
        ? seededShufflePermutation(right.length, String(block.id || 'matching'))
        : right.map((_, i) => i);

      const publicCorrectPairs = correctPairs.map(([l, origR]) => [l, perm.indexOf(origR)]);

      if (!Array.isArray(value) || value.length !== correctPairs.length) {
        return { correct: false, explanation, reveal: publicCorrectPairs };
      }

      const expectedSet = new Set(correctPairs.map(([l, r]) => `${l}:${r}`));
      const submittedSet = new Set<string>();
      for (const pair of value) {
        if (!Array.isArray(pair) || pair.length !== 2) {
          return { correct: false, explanation, reveal: publicCorrectPairs };
        }
        const l = Number(pair[0]);
        const pubR = Number(pair[1]);
        const origR = Number.isInteger(pubR) && pubR >= 0 && pubR < perm.length ? perm[pubR] : -1;
        submittedSet.add(`${l}:${origR}`);
      }

      const correct =
        submittedSet.size === expectedSet.size &&
        Array.from(expectedSet).every((key) => submittedSet.has(key));
      return { correct, explanation, reveal: publicCorrectPairs };
    }

    case 'code-trace': {
      const predict = Array.isArray(data.predict) ? data.predict.map(asRecord) : [];
      const trace = Array.isArray(data.trace) ? data.trace.map(asRecord) : [];
      const submitted = asRecord(value);
      const atStep = Number(submitted.atStep);
      const variable = typeof submitted.variable === 'string' ? submitted.variable : undefined;
      const entry = predict.find(
        (p) =>
          p.atStep === atStep &&
          (variable === undefined || p.variable === variable)
      );
      if (!entry) {
        return { correct: false, explanation };
      }

      const tol = typeof entry.tolerance === 'number' ? entry.tolerance : undefined;
      const expected = entry.answer;
      const given = submitted.answer;
      const numericMatch =
        (typeof given === 'string' || typeof given === 'number') &&
        (typeof expected === 'string' || typeof expected === 'number') &&
        compareNumericWithTolerance(given, expected, tol);
      const stringMatch =
        typeof given === 'string' &&
        typeof expected === 'string' &&
        given.trim() === expected.trim();
      const note = typeof trace[atStep]?.note === 'string' ? (trace[atStep].note as string) : undefined;
      return {
        correct: Boolean(numericMatch || stringMatch || numericListMatch(given, expected, tol)),
        explanation: note ?? explanation,
        reveal: expected,
      };
    }

    case 'explain-back': {
      const minChars = typeof data.minChars === 'number' ? data.minChars : 0;
      const rubric = Array.isArray(data.rubric) ? data.rubric : [];
      const modelAnswer = typeof data.modelAnswer === 'string' ? data.modelAnswer : undefined;

      const submittedText =
        typeof value === 'string'
          ? value
          : typeof asRecord(value).text === 'string'
            ? (asRecord(value).text as string)
            : '';

      if (submittedText.trim().length < minChars) {
        return {
          correct: false,
          explanation: `Please write at least ${minChars} characters before submitting.`,
        };
      }

      const checked = asRecord(value).checked;
      if (Array.isArray(checked) && rubric.length > 0) {
        const checkedCount = checked.filter(Boolean).length;
        const passed = checkedCount >= rubric.length * 0.7;
        return {
          correct: passed,
          explanation,
          reveal: modelAnswer,
          alwaysReveal: true,
        };
      }

      return {
        correct: true,
        explanation,
        reveal: modelAnswer,
        alwaysReveal: true,
      };
    }

    case 'prediction-prompt': {
      const text = typeof value === 'string' ? value.trim() : '';
      const valid = text.length > 0;
      return {
        correct: valid,
        explanation,
        reveal: data.answer,
        alwaysReveal: valid,
      };
    }

    case 'visualizer': {
      if (data.lens === 'tensor-shape') {
        const viz = asRecord(data.visualizerData);
        const quizList = Array.isArray(viz.quiz) ? viz.quiz.map(asRecord) : [];
        const submitted = asRecord(value);
        const atStep = Number(submitted.atStep);
        const entry = quizList.find((q) => q.atStep === atStep);
        if (!entry || !Array.isArray(entry.answer)) {
          return { correct: false, explanation };
        }
        const expectedShape = entry.answer.map((n) => Number(n));
        const givenShape = parseShapeInput(submitted.shape ?? submitted.answer);
        const correct =
          givenShape !== null &&
          givenShape.length === expectedShape.length &&
          givenShape.every((dim, i) => dim === expectedShape[i]);
        return { correct, explanation, reveal: expectedShape };
      }
      return { correct: false, explanation };
    }

    default:
      return { correct: false, explanation };
  }
}
