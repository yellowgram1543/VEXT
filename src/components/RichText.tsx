'use client';

import React from 'react';
import 'katex/dist/katex.min.css';
import { InlineMath, BlockMath } from 'react-katex';
import { cn } from '@/lib/utils';
import {
  parseRichText,
  type RichBlock,
  type RichInline,
} from '@/lib/rich-text-parser';

export interface RichTextProps {
  text: string;
  block?: boolean;
  className?: string;
}

function renderLatexError(raw: string, display: boolean) {
  if (display) {
    return (
      <div className="my-2 overflow-x-auto">
        <code className="font-code text-xs text-red-600 bg-red-50 px-2 py-1 rounded border border-red-200 inline-block">
          {raw}
        </code>
      </div>
    );
  }
  return (
    <code className="font-code text-xs text-red-600 bg-red-50 px-1 py-0.5 rounded border border-red-200">
      {raw}
    </code>
  );
}

function SafeBlockMath({ math, raw }: { math: string; raw: string }) {
  return (
    <div className="my-3 overflow-x-auto overflow-y-hidden">
      <BlockMath math={math} renderError={() => renderLatexError(raw, true)} />
    </div>
  );
}

function SafeInlineMath({ math, raw }: { math: string; raw: string }) {
  return <InlineMath math={math} renderError={() => renderLatexError(raw, false)} />;
}

function renderInlines(nodes: RichInline[], keyPrefix: string): React.ReactNode {
  return nodes.map((node, index) => {
    const key = `${keyPrefix}-${index}`;
    switch (node.type) {
      case 'text':
        return <React.Fragment key={key}>{node.text}</React.Fragment>;
      case 'line-break':
        return <br key={key} />;
      case 'code':
        return (
          <code
            key={key}
            className="font-code text-[0.9em] bg-[#F1D6FF]/40 text-[#330C2F] border border-[#330C2F]/15 px-1.5 py-0.5 rounded-[4px]"
          >
            {node.text}
          </code>
        );
      case 'inline-math':
        return <SafeInlineMath key={key} math={node.math} raw={node.raw} />;
      case 'display-math':
        return <SafeBlockMath key={key} math={node.math} raw={node.raw} />;
      case 'bold':
        return (
          <strong key={key} className="font-black">
            {renderInlines(node.children, key)}
          </strong>
        );
      case 'italic':
        return (
          <em key={key} className="italic">
            {renderInlines(node.children, key)}
          </em>
        );
      case 'link':
        return (
          <a
            key={key}
            href={node.href}
            target="_blank"
            rel="noopener noreferrer"
            className="underline decoration-2 underline-offset-2 text-[#7B287D] hover:text-[#330C2F] transition-colors"
          >
            {renderInlines(node.label, key)}
          </a>
        );
    }
  });
}

function renderBlock(node: RichBlock, index: number): React.ReactNode {
  const key = `blk-${index}`;
  switch (node.type) {
    case 'paragraph':
      return (
        <p key={key} className="leading-relaxed">
          {renderInlines(node.children, key)}
        </p>
      );
    case 'display-math':
      return <SafeBlockMath key={key} math={node.math} raw={node.raw} />;
    case 'code-block':
      return (
        <div
          key={key}
          className="my-3 border-2 border-brand-dark rounded-neo-sm overflow-hidden bg-[#1e1e2f] text-slate-100"
        >
          {node.language && (
            <div className="px-3 py-1 bg-[#330C2F] text-[10px] font-code uppercase tracking-widest text-[#F1D6FF] border-b border-white/10">
              {node.language}
            </div>
          )}
          <pre className="p-3 overflow-x-auto text-xs font-code leading-relaxed">
            <code>{node.code}</code>
          </pre>
        </div>
      );
    case 'unordered-list':
      return (
        <ul key={key} className="list-disc pl-5 space-y-1.5 leading-relaxed">
          {node.items.map((item, idx) => (
            <li key={`${key}-li-${idx}`}>{renderInlines(item, `${key}-li-${idx}`)}</li>
          ))}
        </ul>
      );
    case 'ordered-list':
      return (
        <ol key={key} className="list-decimal pl-5 space-y-1.5 leading-relaxed">
          {node.items.map((item, idx) => (
            <li key={`${key}-li-${idx}`}>{renderInlines(item, `${key}-li-${idx}`)}</li>
          ))}
        </ol>
      );
  }
}

/**
 * Shared rich-text renderer for all VEXT content strings.
 * Supports LaTeX ($...$, $$...$$), bold, italic, inline code, fenced code blocks,
 * ordered/unordered lists, safe links, and multi-paragraph text.
 */
export default function RichText({ text, block = false, className }: RichTextProps) {
  if (!text) return null;

  if (block) {
    const cleaned = text.trim().replace(/^\$\$?|\$\$?$/g, '').trim();
    return (
      <div className={cn('my-4 overflow-x-auto overflow-y-hidden', className)}>
        <BlockMath math={cleaned} renderError={() => renderLatexError(text, true)} />
      </div>
    );
  }

  const blocks = parseRichText(text);
  if (blocks.length === 0) return null;

  // Single inline paragraph without block-level display math: render inline <span>
  // so RichText can safely sit inside headings, buttons, or table cells.
  if (
    blocks.length === 1 &&
    blocks[0].type === 'paragraph' &&
    !blocks[0].children.some((n) => n.type === 'display-math')
  ) {
    return (
      <span className={className}>
        {renderInlines(blocks[0].children, 'inline')}
      </span>
    );
  }

  return (
    <div className={cn('space-y-3', className)}>
      {blocks.map((b, i) => renderBlock(b, i))}
    </div>
  );
}
