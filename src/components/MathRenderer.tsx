'use client';

import React from 'react';
import RichText from './RichText';

interface MathRendererProps {
  math: string;
  block?: boolean;
  className?: string;
}

/**
 * Thin compatibility wrapper around RichText for legacy imports.
 * Prefer importing RichText directly in all new code.
 */
export default function MathRenderer({ math, block = false, className }: MathRendererProps) {
  return <RichText text={math} block={block} className={className} />;
}
