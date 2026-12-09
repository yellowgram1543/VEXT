import { describe, it, expect } from 'vitest';
import { isSafeUrl, parseRichInlines, parseRichText } from '@/lib/rich-text-parser';

describe('RichText parser (C0.1)', () => {
  it('parses paragraphs separated by blank lines with bold, italic, code, and inline LaTeX', () => {
    const blocks = parseRichText(
      'A **norm** measures *size* using `np.linalg.norm`.\n\nFor example $\\|(3,4)\\|_2 = 5$.'
    );
    expect(blocks).toHaveLength(2);
    expect(blocks[0]).toEqual({
      type: 'paragraph',
      children: [
        { type: 'text', text: 'A ' },
        { type: 'bold', children: [{ type: 'text', text: 'norm' }] },
        { type: 'text', text: ' measures ' },
        { type: 'italic', children: [{ type: 'text', text: 'size' }] },
        { type: 'text', text: ' using ' },
        { type: 'code', text: 'np.linalg.norm' },
        { type: 'text', text: '.' },
      ],
    });
    expect(blocks[1]).toEqual({
      type: 'paragraph',
      children: [
        { type: 'text', text: 'For example ' },
        { type: 'inline-math', math: '\\|(3,4)\\|_2 = 5', raw: '$\\|(3,4)\\|_2 = 5$' },
        { type: 'text', text: '.' },
      ],
    });
  });

  it('does not confuse multiplication * inside math with italic', () => {
    const nodes = parseRichInlines('Compute $a * b + c * d$ and *emphasize* this.');
    expect(nodes).toEqual([
      { type: 'text', text: 'Compute ' },
      { type: 'inline-math', math: 'a * b + c * d', raw: '$a * b + c * d$' },
      { type: 'text', text: ' and ' },
      { type: 'italic', children: [{ type: 'text', text: 'emphasize' }] },
      { type: 'text', text: ' this.' },
    ]);
  });

  it('supports bold containing inline math and code', () => {
    const nodes = parseRichInlines('**The $\\ell_1$ norm (`L1`)** is sparse.');
    expect(nodes[0]).toEqual({
      type: 'bold',
      children: [
        { type: 'text', text: 'The ' },
        { type: 'inline-math', math: '\\ell_1', raw: '$\\ell_1$' },
        { type: 'text', text: ' norm (' },
        { type: 'code', text: 'L1' },
        { type: 'text', text: ')' },
      ],
    });
  });

  it('parses standalone and multiline display math blocks', () => {
    const blocks = parseRichText('$$\n\\|x\\|_2 = \\sqrt{\\sum x_i^2}\n$$\n\n$$a^2 + b^2 = c^2$$');
    expect(blocks).toEqual([
      {
        type: 'display-math',
        math: '\\|x\\|_2 = \\sqrt{\\sum x_i^2}',
        raw: '$$\n\\|x\\|_2 = \\sqrt{\\sum x_i^2}\n$$',
      },
      {
        type: 'display-math',
        math: 'a^2 + b^2 = c^2',
        raw: '$$a^2 + b^2 = c^2$$',
      },
    ]);
  });

  it('parses fenced code blocks without interpreting markdown or math inside', () => {
    const blocks = parseRichText('```python\n# $not math$ **not bold**\nx = np.abs(v).sum()\n```');
    expect(blocks).toEqual([
      {
        type: 'code-block',
        language: 'python',
        code: '# $not math$ **not bold**\nx = np.abs(v).sum()',
      },
    ]);
  });

  it('parses unordered and ordered lists', () => {
    const blocks = parseRichText(
      '- First **item**\n- Second $x_2$\n\n1. Step one\n2. Step two'
    );
    expect(blocks).toHaveLength(2);
    expect(blocks[0].type).toBe('unordered-list');
    expect(blocks[1].type).toBe('ordered-list');
    if (blocks[0].type === 'unordered-list') {
      expect(blocks[0].items).toHaveLength(2);
    }
    if (blocks[1].type === 'ordered-list') {
      expect(blocks[1].items).toHaveLength(2);
    }
  });

  it('parses safe links and rejects javascript:/data: URLs', () => {
    expect(isSafeUrl('https://example.com/docs')).toBe(true);
    expect(isSafeUrl('http://localhost:3000/chapters/01-norms')).toBe(true);
    expect(isSafeUrl('/chapters/01-norms')).toBe(true);
    expect(isSafeUrl('//evil.com')).toBe(false);
    expect(isSafeUrl('javascript:alert(1)')).toBe(false);
    expect(isSafeUrl('data:text/html,<script>alert(1)</script>')).toBe(false);

    const safeNodes = parseRichInlines('See [MML Book](https://mml-book.github.io/).');
    expect(safeNodes).toEqual([
      { type: 'text', text: 'See ' },
      {
        type: 'link',
        label: [{ type: 'text', text: 'MML Book' }],
        href: 'https://mml-book.github.io/',
      },
      { type: 'text', text: '.' },
    ]);

    const unsafeNodes = parseRichInlines('Ignore [bad](javascript:alert(1)).');
    expect(unsafeNodes).toEqual([{ type: 'text', text: 'Ignore [bad](javascript:alert(1)).' }]);
  });

  it('treats raw HTML tags as plain text (no HTML parsing)', () => {
    const nodes = parseRichInlines('<script>alert(1)</script>');
    expect(nodes).toEqual([{ type: 'text', text: '<script>alert(1)</script>' }]);
  });

  it('handles escaped dollar signs', () => {
    const nodes = parseRichInlines('Cost is \\$50 and $x = 2$.');
    expect(nodes).toEqual([
      { type: 'text', text: 'Cost is $50 and ' },
      { type: 'inline-math', math: 'x = 2', raw: '$x = 2$' },
      { type: 'text', text: '.' },
    ]);
  });
});
