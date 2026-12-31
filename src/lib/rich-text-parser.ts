/**
 * Pure, dependency-free parser for VEXT RichText (markdown subset + LaTeX).
 *
 * Security: produces a typed AST only. Raw HTML is never parsed or injected.
 * Links are restricted to http://, https://, and safe relative paths (/...).
 */

export type RichInline =
  | { type: 'text'; text: string }
  | { type: 'line-break' }
  | { type: 'code'; text: string }
  | { type: 'inline-math'; math: string; raw: string }
  | { type: 'display-math'; math: string; raw: string }
  | { type: 'bold'; children: RichInline[] }
  | { type: 'italic'; children: RichInline[] }
  | { type: 'link'; label: RichInline[]; href: string }
  | { type: 'glossary-term'; term: string };

export type RichBlock =
  | { type: 'paragraph'; children: RichInline[] }
  | { type: 'display-math'; math: string; raw: string }
  | { type: 'code-block'; language?: string; code: string }
  | { type: 'unordered-list'; items: RichInline[][] }
  | { type: 'ordered-list'; items: RichInline[][] };

export function isSafeUrl(raw: string): boolean {
  const trimmed = raw.trim();
  if (!trimmed) return false;
  if (trimmed.startsWith('/') && !trimmed.startsWith('//')) return true;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:';
  } catch {
    return false;
  }
}

/**
 * Find the closing delimiter for **bold** or *italic* while skipping over
 * inline code (`...`) and math ($...$ / $$...$$).
 */
function findClosingEmphasis(src: string, start: number, delim: '**' | '*'): number {
  let i = start;
  while (i < src.length) {
    const ch = src[i];
    if (ch === '\\' && i + 1 < src.length) {
      i += 2;
      continue;
    }
    if (ch === '`') {
      const end = src.indexOf('`', i + 1);
      if (end !== -1) {
        i = end + 1;
        continue;
      }
    }
    if (ch === '$') {
      if (src[i + 1] === '$') {
        const end = src.indexOf('$$', i + 2);
        if (end !== -1) {
          i = end + 2;
          continue;
        }
      } else {
        const end = findClosingInlineMath(src, i + 1);
        if (end !== -1) {
          i = end + 1;
          continue;
        }
      }
    }
    if (delim === '**') {
      if (src[i] === '*' && src[i + 1] === '*') {
        return i;
      }
    } else {
      if (src[i] === '*' && src[i + 1] !== '*' && (i === start || src[i - 1] !== '*')) {
        if (i > start && !/\s/.test(src[i - 1])) {
          return i;
        }
      }
    }
    i += 1;
  }
  return -1;
}

/**
 * Find the closing `$` of an inline math span `$...$`.
 * Respects `\$` escapes and does not cross a blank line.
 */
function findClosingInlineMath(src: string, start: number): number {
  let i = start;
  while (i < src.length) {
    if (src[i] === '\\' && i + 1 < src.length) {
      i += 2;
      continue;
    }
    if (src[i] === '\n' && src[i + 1] === '\n') {
      return -1;
    }
    if (src[i] === '$' && src[i + 1] !== '$') {
      return i;
    }
    i += 1;
  }
  return -1;
}

export function parseRichInlines(src: string): RichInline[] {
  const nodes: RichInline[] = [];
  let textBuf = '';

  const flushText = () => {
    if (textBuf) {
      nodes.push({ type: 'text', text: textBuf });
      textBuf = '';
    }
  };

  let i = 0;
  while (i < src.length) {
    const ch = src[i];

    // Escaped dollar outside math: \$ -> $
    if (ch === '\\' && src[i + 1] === '$') {
      textBuf += '$';
      i += 2;
      continue;
    }

    // Single line break inside a paragraph
    if (ch === '\n') {
      flushText();
      nodes.push({ type: 'line-break' });
      i += 1;
      continue;
    }

    // Inline code: `...`
    if (ch === '`') {
      const end = src.indexOf('`', i + 1);
      if (end !== -1 && !src.slice(i + 1, end).includes('\n')) {
        flushText();
        nodes.push({ type: 'code', text: src.slice(i + 1, end) });
        i = end + 1;
        continue;
      }
    }

    // Display math: $$...$$
    if (ch === '$' && src[i + 1] === '$') {
      const end = src.indexOf('$$', i + 2);
      if (end !== -1) {
        const inner = src.slice(i + 2, end);
        if (inner.trim().length > 0) {
          flushText();
          nodes.push({
            type: 'display-math',
            math: inner.trim(),
            raw: src.slice(i, end + 2),
          });
          i = end + 2;
          continue;
        }
      }
    }

    // Inline math: $...$
    if (ch === '$' && src[i + 1] !== '$') {
      const end = findClosingInlineMath(src, i + 1);
      if (end !== -1) {
        const inner = src.slice(i + 1, end);
        if (inner.length > 0 && inner.trim().length > 0) {
          flushText();
          nodes.push({
            type: 'inline-math',
            math: inner,
            raw: src.slice(i, end + 1),
          });
          i = end + 1;
          continue;
        }
      }
    }

    // Bold: **...**
    if (ch === '*' && src[i + 1] === '*') {
      const end = findClosingEmphasis(src, i + 2, '**');
      if (end !== -1 && end > i + 2) {
        flushText();
        nodes.push({
          type: 'bold',
          children: parseRichInlines(src.slice(i + 2, end)),
        });
        i = end + 2;
        continue;
      }
    }

    // Italic: *...* (must not start with whitespace)
    if (ch === '*' && src[i + 1] !== '*' && src[i + 1] && !/\s/.test(src[i + 1])) {
      const end = findClosingEmphasis(src, i + 1, '*');
      if (end !== -1 && end > i + 1) {
        flushText();
        nodes.push({
          type: 'italic',
          children: parseRichInlines(src.slice(i + 1, end)),
        });
        i = end + 1;
        continue;
      }
    }

    // Glossary hover term: [[term]]. Only terms that start with a letter and contain no
    // commas or inner brackets count, so NumPy-style matrices such as [[2, 1], [1, 2]]
    // or symbolic pairs like [[r, p]] stay literal text.
    if (ch === '[' && src[i + 1] === '[') {
      const closeDouble = src.indexOf(']]', i + 2);
      if (closeDouble !== -1) {
        const term = src.slice(i + 2, closeDouble).trim();
        if (
          term.length > 0 &&
          !term.includes('\n') &&
          !term.includes(',') &&
          !term.includes('[') &&
          !term.includes(']') &&
          /^[A-Za-z]/.test(term)
        ) {
          flushText();
          nodes.push({ type: 'glossary-term', term });
          i = closeDouble + 2;
          continue;
        }
      }
    }

    // Markdown link: [label](url)
    if (ch === '[') {
      const closeBracket = src.indexOf(']', i + 1);
      if (closeBracket !== -1 && src[closeBracket + 1] === '(') {
        const closeParen = src.indexOf(')', closeBracket + 2);
        if (closeParen !== -1) {
          const labelStr = src.slice(i + 1, closeBracket);
          const hrefStr = src.slice(closeBracket + 2, closeParen).trim();
          if (labelStr.length > 0 && isSafeUrl(hrefStr)) {
            flushText();
            nodes.push({
              type: 'link',
              label: parseRichInlines(labelStr),
              href: hrefStr,
            });
            i = closeParen + 1;
            continue;
          }
        }
      }
    }

    textBuf += ch;
    i += 1;
  }

  flushText();
  return nodes;
}

const UNORDERED_ITEM_RE = /^\s*[-*]\s+(.*)$/;
const ORDERED_ITEM_RE = /^\s*\d+\.\s+(.*)$/;
const FENCE_OPEN_RE = /^\s*```([\w+-]*)\s*$/;
const FENCE_CLOSE_RE = /^\s*```\s*$/;

export function parseRichText(rawInput: string): RichBlock[] {
  if (!rawInput) return [];

  const normalized = rawInput.replace(/\r\n?/g, '\n');
  const lines = normalized.split('\n');
  const blocks: RichBlock[] = [];

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];

    // Skip blank lines
    if (line.trim() === '') {
      i += 1;
      continue;
    }

    // Fenced code block
    const fenceMatch = line.match(FENCE_OPEN_RE);
    if (fenceMatch) {
      const language = fenceMatch[1] || undefined;
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !FENCE_CLOSE_RE.test(lines[i])) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length && FENCE_CLOSE_RE.test(lines[i])) {
        i += 1;
      }
      blocks.push({
        type: 'code-block',
        language,
        code: codeLines.join('\n'),
      });
      continue;
    }

    // Standalone display math block: $$...$$ (single line or multi-line)
    const trimmed = line.trim();
    if (trimmed.startsWith('$$')) {
      if (trimmed.length > 4 && trimmed.endsWith('$$')) {
        const inner = trimmed.slice(2, -2).trim();
        blocks.push({ type: 'display-math', math: inner, raw: trimmed });
        i += 1;
        continue;
      }
      if (trimmed === '$$') {
        const mathLines: string[] = [];
        let j = i + 1;
        while (j < lines.length && lines[j].trim() !== '$$') {
          mathLines.push(lines[j]);
          j += 1;
        }
        if (j < lines.length && lines[j].trim() === '$$') {
          const inner = mathLines.join('\n').trim();
          blocks.push({
            type: 'display-math',
            math: inner,
            raw: `$$\n${mathLines.join('\n')}\n$$`,
          });
          i = j + 1;
          continue;
        }
      }
    }

    // Unordered list
    if (UNORDERED_ITEM_RE.test(line)) {
      const items: RichInline[][] = [];
      while (i < lines.length) {
        const m = lines[i].match(UNORDERED_ITEM_RE);
        if (!m) break;
        items.push(parseRichInlines(m[1]));
        i += 1;
      }
      blocks.push({ type: 'unordered-list', items });
      continue;
    }

    // Ordered list
    if (ORDERED_ITEM_RE.test(line)) {
      const items: RichInline[][] = [];
      while (i < lines.length) {
        const m = lines[i].match(ORDERED_ITEM_RE);
        if (!m) break;
        items.push(parseRichInlines(m[1]));
        i += 1;
      }
      blocks.push({ type: 'ordered-list', items });
      continue;
    }

    // Paragraph: collect lines until blank line or another block opener
    const paraLines: string[] = [];
    while (i < lines.length) {
      const cur = lines[i];
      if (cur.trim() === '') break;
      if (
        paraLines.length > 0 &&
        (FENCE_OPEN_RE.test(cur) ||
          UNORDERED_ITEM_RE.test(cur) ||
          ORDERED_ITEM_RE.test(cur) ||
          cur.trim() === '$$')
      ) {
        break;
      }
      paraLines.push(cur);
      i += 1;
    }
    blocks.push({
      type: 'paragraph',
      children: parseRichInlines(paraLines.join('\n')),
    });
  }

  return blocks;
}
