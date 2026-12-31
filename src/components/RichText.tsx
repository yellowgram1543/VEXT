'use client';

import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import 'katex/dist/katex.min.css';
import { InlineMath, BlockMath } from 'react-katex';
import { cn } from '@/lib/utils';
import {
  parseRichText,
  type RichBlock,
  type RichInline,
} from '@/lib/rich-text-parser';
import { useGlossaryLookup } from '@/components/GlossaryContext';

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

const POPOVER_GAP = 6;
const POPOVER_VIEWPORT_PAD = 12;
const POPOVER_FALLBACK_WIDTH = 256;
const POPOVER_FALLBACK_HEIGHT = 120;

function GlossaryTermPopover({ term }: { term: string }) {
  const entry = useGlossaryLookup(term);
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number; ready: boolean }>({
    top: 0,
    left: 0,
    ready: false,
  });

  const triggerRef = useRef<HTMLButtonElement>(null);
  const tooltipRef = useRef<HTMLSpanElement>(null);
  const closeTimerRef = useRef<number | null>(null);

  const cancelClose = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const openPopover = useCallback(() => {
    cancelClose();
    setOpen(true);
  }, [cancelClose]);

  const scheduleClose = useCallback(() => {
    cancelClose();
    closeTimerRef.current = window.setTimeout(() => {
      setOpen(false);
      closeTimerRef.current = null;
    }, 120);
  }, [cancelClose]);

  const updatePosition = useCallback(() => {
    const trigger = triggerRef.current;
    if (!trigger) return;

    const triggerRect = trigger.getBoundingClientRect();
    const tooltipRect = tooltipRef.current?.getBoundingClientRect();
    const width = tooltipRect?.width || POPOVER_FALLBACK_WIDTH;
    const height = tooltipRect?.height || POPOVER_FALLBACK_HEIGHT;

    const vw = window.innerWidth;
    const vh = window.innerHeight;

    const spaceBelow = vh - triggerRect.bottom - POPOVER_VIEWPORT_PAD;
    const spaceAbove = triggerRect.top - POPOVER_VIEWPORT_PAD;

    const placeBelow = spaceBelow >= height + POPOVER_GAP || spaceBelow >= spaceAbove;
    const top = placeBelow
      ? Math.min(vh - height - POPOVER_VIEWPORT_PAD, triggerRect.bottom + POPOVER_GAP)
      : Math.max(POPOVER_VIEWPORT_PAD, triggerRect.top - height - POPOVER_GAP);

    const maxLeft = Math.max(POPOVER_VIEWPORT_PAD, vw - width - POPOVER_VIEWPORT_PAD);
    const left = Math.min(Math.max(POPOVER_VIEWPORT_PAD, triggerRect.left), maxLeft);

    setPos({ top, left, ready: true });
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
  }, [open, entry, updatePosition]);

  useEffect(() => {
    if (!open) return;

    const handleScrollOrResize = () => updatePosition();
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    const handlePointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (
        target &&
        !triggerRef.current?.contains(target) &&
        !tooltipRef.current?.contains(target)
      ) {
        setOpen(false);
      }
    };

    window.addEventListener('scroll', handleScrollOrResize, { capture: true, passive: true });
    window.addEventListener('resize', handleScrollOrResize, { passive: true });
    window.addEventListener('keydown', handleKeyDown);
    document.addEventListener('pointerdown', handlePointerDown);

    return () => {
      window.removeEventListener('scroll', handleScrollOrResize, true);
      window.removeEventListener('resize', handleScrollOrResize);
      window.removeEventListener('keydown', handleKeyDown);
      document.removeEventListener('pointerdown', handlePointerDown);
    };
  }, [open, updatePosition]);

  useEffect(() => () => cancelClose(), [cancelClose]);

  if (!entry) {
    return (
      <span className="underline decoration-dotted decoration-2 underline-offset-2 text-[#7B287D]">
        {term}
      </span>
    );
  }

  return (
    <span
      className="relative inline-block"
      onMouseEnter={openPopover}
      onMouseLeave={scheduleClose}
    >
      <button
        ref={triggerRef}
        type="button"
        onClick={() => {
          cancelClose();
          setOpen((o) => !o);
        }}
        onFocus={openPopover}
        onBlur={scheduleClose}
        aria-expanded={open}
        className="underline decoration-dotted decoration-2 underline-offset-4 decoration-[#7B287D] font-bold text-[#7B287D] hover:text-brand-dark focus:outline-none"
      >
        {term}
      </button>
      {open &&
        typeof document !== 'undefined' &&
        createPortal(
          <span
            ref={tooltipRef}
            role="tooltip"
            onMouseEnter={cancelClose}
            onMouseLeave={scheduleClose}
            style={{
              position: 'fixed',
              top: pos.top,
              left: pos.left,
              visibility: pos.ready ? 'visible' : 'hidden',
            }}
            className="z-[70] w-64 max-w-[calc(100vw-24px)] p-3 bg-white border-2 border-brand-dark rounded-neo shadow-[4px_4px_0px_0px_#330C2F] text-left block"
          >
            <span className="block text-xs font-black uppercase tracking-wider text-[#7B287D]">
              {entry.term}
            </span>
            {entry.latex && (
              <span className="block my-1 text-xs text-brand-dark">
                <SafeInlineMath math={entry.latex} raw={entry.latex} />
              </span>
            )}
            <span className="block text-xs font-medium text-brand-dark/90 leading-snug">
              <RichText text={entry.definition} />
            </span>
          </span>,
          document.body
        )}
    </span>
  );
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
      case 'glossary-term':
        return <GlossaryTermPopover key={key} term={node.term} />;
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
            <div className="px-3 py-1 bg-[#330C2F] text-xs font-code uppercase tracking-widest text-[#F1D6FF] border-b border-white/10">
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
