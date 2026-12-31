/**
 * Centralized block width rules (U1).
 *
 * Text-like blocks are capped at --reading-w (720px) for ~70 chars/line.
 * Wide blocks (visualizers, tables, runnable code, code traces, wide figures)
 * are capped at --wide-w (1040px).
 */

export const WIDE_BLOCK_TYPES = new Set<string>([
  'visualizer',
  'comparison',
  'runnable-code',
  'notebook-code',
  'code-trace',
  'matrix',
]);

export function isWideBlock(block: {
  type?: string;
  data?: unknown;
  maxWidth?: number;
}): boolean {
  if (!block?.type) return false;
  if (WIDE_BLOCK_TYPES.has(block.type)) return true;

  if (block.type === 'figure') {
    const dataMax =
      block.data && typeof block.data === 'object' && 'maxWidth' in block.data
        ? Number((block.data as { maxWidth?: unknown }).maxWidth)
        : undefined;
    const width = block.maxWidth ?? dataMax;
    if (typeof width === 'number' && !Number.isNaN(width) && width > 720) {
      return true;
    }
  }

  return false;
}

export function getBlockWidthClass(block: {
  type?: string;
  data?: unknown;
  maxWidth?: number;
}): 'wide-col' | 'reading-col' {
  return isWideBlock(block) ? 'wide-col' : 'reading-col';
}
