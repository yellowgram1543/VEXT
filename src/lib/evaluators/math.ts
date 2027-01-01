import { simplify, evaluate, parse, type MathNode } from 'mathjs';
import {
  compareNumericWithTolerance,
  DEFAULT_NUMERICAL_TOLERANCE,
  parseNumericRange,
  parseNumericValue,
} from '@/lib/quiz-grading';
import { createSeededRng } from '@/lib/probability-lab';

export const DEFAULT_EXPRESSION_TOLERANCE = 1e-6;

const BUILTIN_CONSTANTS = new Set(['e', 'pi', 'PI', 'tau', 'phi', 'i', 'Infinity', 'NaN']);

/**
 * Extracts free symbol names from a parsed mathjs AST (excluding function names and constants).
 */
function extractSymbolNames(node: MathNode): string[] {
  const names = new Set<string>();
  node.traverse((child, path, parent) => {
    if (child.type === 'SymbolNode') {
      // Skip function callee names (e.g. `sin` in `sin(x)`)
      if (parent && parent.type === 'FunctionNode' && path === 'fn') return;
      const sym = (child as unknown as { name: string }).name;
      if (sym && !BUILTIN_CONSTANTS.has(sym)) {
        names.add(sym);
      }
    }
  });
  return Array.from(names);
}

/**
 * Parses a mathjs expression and returns its LaTeX string for live KaTeX preview (Q4).
 */
export function expressionToLatex(
  expr: string
): { ok: true; tex: string } | { ok: false; error: string } {
  const trimmed = expr.trim();
  if (!trimmed) return { ok: true, tex: '' };
  try {
    const node = parse(trimmed);
    const tex = node.toTex({ parenthesis: 'auto' });
    return { ok: true, tex };
  } catch {
    return { ok: false, error: "Couldn't read that expression" };
  }
}

export interface ExpressionCompareResult {
  status: 'correct' | 'incorrect' | 'parse-error';
  message?: string;
}

/**
 * Q4 symbolic expression checker:
 * Parses both expressions via mathjs and compares them numerically at 5 deterministic
 * seeded points for the listed `variables` (tolerance default 1e-6).
 * Returns `parse-error` (not `incorrect`) when the learner's input cannot be parsed.
 */
export function compareExpression(
  input: string,
  expected: string,
  variables?: string[],
  tolerance: number = DEFAULT_EXPRESSION_TOLERANCE
): ExpressionCompareResult {
  const trimmedIn = (input ?? '').trim();
  const trimmedExp = (expected ?? '').trim();
  if (!trimmedIn) {
    return { status: 'parse-error', message: "Couldn't read that expression" };
  }

  let inNode: MathNode;
  let expNode: MathNode;
  try {
    inNode = parse(trimmedIn);
  } catch {
    return { status: 'parse-error', message: "Couldn't read that expression" };
  }

  try {
    expNode = parse(trimmedExp);
  } catch {
    return { status: 'incorrect', message: 'Invalid reference expression.' };
  }

  let inCompiled;
  let expCompiled;
  try {
    inCompiled = inNode.compile();
    expCompiled = expNode.compile();
  } catch {
    return { status: 'parse-error', message: "Couldn't read that expression" };
  }

  const varList =
    variables && variables.length > 0
      ? variables
      : Array.from(new Set([...extractSymbolNames(expNode), ...extractSymbolNames(inNode)]));

  // If the learner introduced an unknown variable not in `variables`, flag parse-error
  if (variables && variables.length > 0) {
    const allowed = new Set(variables);
    const usedIn = extractSymbolNames(inNode);
    const unknown = usedIn.find((v) => !allowed.has(v));
    if (unknown) {
      return {
        status: 'parse-error',
        message: `Couldn't read that expression (unexpected symbol "${unknown}")`,
      };
    }
  }

  // Constant expression (no variables)
  if (varList.length === 0) {
    try {
      const vIn = inCompiled.evaluate({});
      const vExp = expCompiled.evaluate({});
      if (typeof vIn !== 'number' || !Number.isFinite(vIn)) {
        return { status: 'parse-error', message: "Couldn't read that expression" };
      }
      if (typeof vExp !== 'number' || !Number.isFinite(vExp)) {
        return { status: 'incorrect' };
      }
      return { status: Math.abs(vIn - vExp) <= tolerance ? 'correct' : 'incorrect' };
    } catch {
      return { status: 'parse-error', message: "Couldn't read that expression" };
    }
  }

  // Compare at 5 deterministic seeded points in [0.5, 4.5] (positive to stay in domain of log/sqrt)
  const rng = createSeededRng(1337);
  let validPoints = 0;
  let attempts = 0;
  while (validPoints < 5 && attempts < 25) {
    attempts += 1;
    const scope: Record<string, number> = {};
    for (const v of varList) {
      scope[v] = 0.5 + rng() * 4.0;
    }

    let vExp: unknown;
    try {
      vExp = expCompiled.evaluate(scope);
    } catch {
      continue;
    }
    if (typeof vExp !== 'number' || !Number.isFinite(vExp)) continue;

    let vIn: unknown;
    try {
      vIn = inCompiled.evaluate(scope);
    } catch {
      return { status: 'parse-error', message: "Couldn't read that expression" };
    }
    if (typeof vIn !== 'number' || !Number.isFinite(vIn)) {
      return { status: 'incorrect' };
    }

    validPoints += 1;
    const scale = Math.max(1, Math.abs(vExp));
    if (Math.abs(vIn - vExp) > tolerance * scale) {
      return { status: 'incorrect' };
    }
  }

  return { status: validPoints >= 5 ? 'correct' : 'incorrect' };
}

/**
 * Compares two mathematical expressions for numerical or symbolic equality.
 * Plain numbers and simple fractions use numerical comparison with tolerance;
 * symbolic expressions use mathjs simplification and numeric sampling.
 */
export function compareMath(
  input: string,
  expected: string,
  numericTolerance?: number
): boolean {
  if (!input || !expected) return false;

  // Plain numbers and ranges such as "0.85..0.95"
  if (parseNumericRange(expected) || parseNumericValue(expected) !== null) {
    if (compareNumericWithTolerance(input, expected, numericTolerance)) return true;
    if (parseNumericRange(expected) || parseNumericValue(input) !== null) return false;
  }
  const tolerance = numericTolerance ?? DEFAULT_NUMERICAL_TOLERANCE;

  const toExpression = (expr: string) => {
    const clean = expr.trim();
    if (clean.includes('=')) {
      const [left, right] = clean.split('=');
      return `(${left}) - (${right})`;
    }
    return `(${clean})`;
  };

  try {
    const expr1 = toExpression(input);
    const expr2 = toExpression(expected);

    // 1. Difference check: (expr1) - (expr2) should simplify to 0
    const diff = simplify(`(${expr1}) - (${expr2})`).toString();
    if (diff === '0') return true;

    // 2. Fallback: compare strings of simplified versions
    const s1 = simplify(expr1).toString();
    const s2 = simplify(expr2).toString();
    if (s1 === s2) return true;

    // 3. Robust Fallback: Numeric Sampling
    const combined = `(${expr1}) - (${expr2})`;
    const testVars = ['x', 'y', 'z', 'a', 'b', 'c', 'm', 'n'];
    const scope1: Record<string, number> = {};
    const scope2: Record<string, number> = {};

    for (const baseVal of [1.5, 3.7]) {
      testVars.forEach((v, index) => {
        scope1[v] = baseVal + index * 0.1;
        scope2[v] = baseVal + 0.5 + index * 0.1;
      });

      try {
        const val1 = evaluate(combined, scope1);
        const val2 = evaluate(combined, scope2);
        if (Math.abs(val1) > 1e-10 || Math.abs(val2) > 1e-10) return false;
      } catch {
        return false;
      }
    }

    return true;
  } catch {
    return false;
  }
}
