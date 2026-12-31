import { describe, it, expect } from 'vitest';
import { parseRichInlines } from '@/lib/rich-text-parser';

// [[term]] is a glossary link only when the term starts with a letter.
// Matrices written NumPy-style, e.g. in worked-example titles, must stay literal text.
describe('RichText parser: glossary links vs literal matrices', () => {
  it('still parses a normal glossary link', () => {
    const nodes = parseRichInlines('A [[norm]] measures size.');
    expect(nodes).toContainEqual({ type: 'glossary-term', term: 'norm' });
  });

  it('keeps a NumPy-style matrix as plain text', () => {
    const nodes = parseRichInlines('Diagonalising [[4, 1], [2, 3]]');
    expect(nodes.some((n) => n.type === 'glossary-term')).toBe(false);
    const text = nodes.map((n) => ('text' in n ? n.text : '')).join('');
    expect(text).toContain('[[4, 1], [2, 3]]');
  });

  it('keeps a matrix with a minus sign as plain text', () => {
    const nodes = parseRichInlines('The SVD of [[2, 2], [−1, 1]]');
    expect(nodes.some((n) => n.type === 'glossary-term')).toBe(false);
  });

  it('keeps symbolic comma-separated matrices like [[r, p]] as plain text', () => {
    const nodes = parseRichInlines('Compare [[r, p]] with [[p, r]] and [[k, p]].');
    expect(nodes.some((n) => n.type === 'glossary-term')).toBe(false);
    const text = nodes.map((n) => ('text' in n ? n.text : '')).join('');
    expect(text).toContain('[[r, p]]');
    expect(text).toContain('[[k, p]]');
  });
});
