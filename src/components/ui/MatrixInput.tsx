'use client';

import React from 'react';
import { cn } from '@/lib/utils';

export interface MatrixInputProps {
  rows: number;
  cols: number;
  value: string[][];
  onChange: (next: string[][]) => void;
  disabled?: boolean;
  ariaLabelPrefix?: string;
  className?: string;
}

export function createEmptyMatrix(rows: number, cols: number): string[][] {
  return Array.from({ length: Math.max(1, rows) }, () =>
    Array.from({ length: Math.max(1, cols) }, () => '')
  );
}

export function isMatrixFilled(grid: string[][]): boolean {
  return (
    grid.length > 0 &&
    grid.every((row) => row.length > 0 && row.every((cell) => cell.trim().length > 0))
  );
}

export default function MatrixInput({
  rows,
  cols,
  value,
  onChange,
  disabled = false,
  ariaLabelPrefix = 'Matrix entry',
  className,
}: MatrixInputProps) {
  const safeRows = Math.max(1, rows);
  const safeCols = Math.max(1, cols);

  const normalized: string[][] = Array.from({ length: safeRows }, (_, r) =>
    Array.from({ length: safeCols }, (_, c) => value?.[r]?.[c] ?? '')
  );

  const updateCell = (r: number, c: number, nextVal: string) => {
    const copy = normalized.map((row) => [...row]);
    copy[r][c] = nextVal;
    onChange(copy);
  };

  return (
    <div className={cn('inline-flex items-stretch gap-2 max-w-full overflow-x-auto py-1', className)}>
      {/* Left bracket */}
      <div
        aria-hidden="true"
        className="w-2.5 border-l-3 border-t-3 border-b-3 border-brand-dark rounded-l-[4px] shrink-0"
      />
      <div
        className="grid gap-2"
        style={{ gridTemplateColumns: `repeat(${safeCols}, minmax(64px, 84px))` }}
      >
        {normalized.map((row, r) =>
          row.map((cell, c) => (
            <input
              key={`${r}-${c}`}
              type="text"
              inputMode="decimal"
              value={cell}
              disabled={disabled}
              onChange={(e) => updateCell(r, c, e.target.value)}
              placeholder="0"
              aria-label={`${ariaLabelPrefix} row ${r + 1} column ${c + 1}`}
              className="w-full px-2.5 py-2 text-center font-code font-bold text-sm bg-white border-2 border-brand-dark rounded-neo-sm focus:outline-none focus:border-[#7B287D] focus:bg-[#F1D6FF]/20 disabled:opacity-50"
            />
          ))
        )}
      </div>
      {/* Right bracket */}
      <div
        aria-hidden="true"
        className="w-2.5 border-r-3 border-t-3 border-b-3 border-brand-dark rounded-r-[4px] shrink-0"
      />
    </div>
  );
}
