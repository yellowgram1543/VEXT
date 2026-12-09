'use client';

import React, { useState, useMemo } from 'react';
import { RotateCcw, ChevronLeft, ChevronRight, CheckCircle2, Table2, Undo2 } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  toFractionMatrix,
  applyRowOp,
  formatFraction,
  formatRowOpLatex,
  analyzeEchelon,
  type RowOp,
} from '@/lib/row-reduction';

export interface RowReductionData {
  matrix?: Array<Array<number | string>>;
  augmented?: boolean;
  mode?: 'guided' | 'free';
  steps?: RowOp[];
  instructions?: string;
}

export default function RowReductionVisualizer({
  data,
  title,
  className,
}: {
  data?: RowReductionData;
  title?: string;
  className?: string;
}) {
  const augmented = Boolean(data?.augmented);
  const mode = data?.mode === 'free' ? 'free' : 'guided';
  const guidedSteps = useMemo(() => (Array.isArray(data?.steps) ? data.steps : []), [data]);

  const initialMatrix = useMemo(
    () => toFractionMatrix(Array.isArray(data?.matrix) ? data.matrix : []),
    [data]
  );
  const numRows = initialMatrix.length;
  const numCols = numRows > 0 ? initialMatrix[0].length : 0;

  // Guided mode state
  const [stepIdx, setStepIdx] = useState(0);

  // Free mode state
  const [freeOps, setFreeOps] = useState<RowOp[]>([]);
  const [opKind, setOpKind] = useState<'swap' | 'scale' | 'add'>('add');
  const [rowA, setRowA] = useState(0);
  const [rowB, setRowB] = useState(Math.min(1, Math.max(0, numRows - 1)));
  const [factorText, setFactorText] = useState('1');
  const [opError, setOpError] = useState<string | null>(null);

  const appliedOps = mode === 'guided' ? guidedSteps.slice(0, stepIdx) : freeOps;

  const currentMatrix = useMemo(() => {
    let m = initialMatrix;
    for (const op of appliedOps) {
      m = applyRowOp(m, op);
    }
    return m;
  }, [initialMatrix, appliedOps]);

  const echelon = useMemo(
    () => analyzeEchelon(currentMatrix, augmented),
    [currentMatrix, augmented]
  );
  const pivotSet = useMemo(
    () => new Set(echelon.pivots.map((p) => `${p.row}:${p.col}`)),
    [echelon.pivots]
  );

  const handleReset = () => {
    setStepIdx(0);
    setFreeOps([]);
    setOpError(null);
  };

  const handleApplyFreeOp = () => {
    setOpError(null);
    try {
      if (opKind === 'swap') {
        if (rowA === rowB) {
          setOpError('Choose two different rows to swap.');
          return;
        }
        setFreeOps((prev) => [...prev, { op: 'swap', a: rowA, b: rowB }]);
        return;
      }
      if (!factorText.trim() || factorText.trim() === '0') {
        setOpError('Factor must be a non-zero integer or fraction (e.g. -1/2).');
        return;
      }
      if (opKind === 'scale') {
        const candidate: RowOp = { op: 'scale', row: rowA, factor: factorText.trim() };
        applyRowOp(currentMatrix, candidate); // validate fraction syntax
        setFreeOps((prev) => [...prev, candidate]);
        return;
      }
      if (rowA === rowB) {
        setOpError('Target and source rows must be different.');
        return;
      }
      const candidate: RowOp = {
        op: 'add',
        target: rowA,
        source: rowB,
        factor: factorText.trim(),
      };
      applyRowOp(currentMatrix, candidate);
      setFreeOps((prev) => [...prev, candidate]);
    } catch {
      setOpError('Could not parse factor. Use integers or fractions like 1/2 or -3.');
    }
  };

  if (numRows === 0) {
    return process.env.NODE_ENV !== 'production' ? (
      <div className="my-4 font-code text-xs text-slate-400">missing: visualizerData.matrix</div>
    ) : null;
  }

  const lastOp = appliedOps.length > 0 ? appliedOps[appliedOps.length - 1] : null;

  return (
    <div
      className={cn(
        'my-8 bg-white border-3 border-brand-dark rounded-neo p-4 sm:p-6 shadow-[6px_6px_0px_0px_#330C2F] flex flex-col gap-5',
        className
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b-2 border-brand-dark/10 pb-3">
        <div className="space-y-1">
          <h4 className="text-xs font-black uppercase tracking-widest text-brand-dark flex items-center gap-2">
            <Table2 className="w-4 h-4 text-[#7B287D]" aria-hidden="true" />
            <RichText text={title || 'Gaussian Elimination (Row Reduction)'} />
          </h4>
          {data?.instructions && (
            <p className="text-xs font-bold text-brand-dark/60">
              <RichText text={data.instructions} />
            </p>
          )}
        </div>
        <button
          type="button"
          onClick={handleReset}
          aria-label="Reset row reduction"
          className="px-3 py-1.5 bg-slate-100 hover:bg-[#F1D6FF] border-2 border-brand-dark rounded-neo-sm text-[10px] font-black uppercase tracking-widest flex items-center gap-1.5 transition-colors"
        >
          <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" /> Reset
        </button>
      </div>

      {/* Exact Rational Matrix Display */}
      <div className="overflow-x-auto py-2 flex justify-center">
        <div className="inline-flex items-stretch gap-2">
          <div aria-hidden="true" className="w-3 border-l-3 border-t-3 border-b-3 border-brand-dark rounded-l-[4px]" />
          <table className="border-collapse font-code text-sm sm:text-base font-black text-brand-dark">
            <tbody>
              {currentMatrix.map((row, r) => (
                <tr key={r}>
                  {row.map((cell, c) => {
                    const isPivot = pivotSet.has(`${r}:${c}`);
                    const isAugmentedSep = augmented && numCols > 1 && c === numCols - 1;
                    return (
                      <td
                        key={c}
                        className={cn(
                          'px-3 sm:px-4 py-2 text-center min-w-[52px]',
                          isAugmentedSep && 'border-l-3 border-dashed border-[#7B287D]',
                          isPivot && 'bg-[#F1D6FF] text-[#7B287D] rounded'
                        )}
                      >
                        {formatFraction(cell)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          <div aria-hidden="true" className="w-3 border-r-3 border-t-3 border-b-3 border-brand-dark rounded-r-[4px]" />
        </div>
      </div>

      {/* Echelon status badges */}
      {(echelon.isRREF || echelon.isREF) && (
        <div className="flex justify-center">
          <span className="inline-flex items-center gap-1.5 px-3 py-1 bg-green-100 border-2 border-green-700 text-green-900 rounded-full text-[11px] font-black uppercase tracking-widest">
            <CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />
            {echelon.isRREF ? 'Reduced row echelon form reached' : 'Row echelon form reached'}
          </span>
        </div>
      )}

      {/* Active operation note */}
      <div className="text-center text-xs sm:text-sm font-bold text-brand-dark/80 min-h-[24px]">
        {lastOp ? (
          <span>
            Last operation: <RichText text={formatRowOpLatex(lastOp)} />
          </span>
        ) : (
          <span className="text-brand-dark/45">Initial matrix</span>
        )}
      </div>

      {/* Guided Controls */}
      {mode === 'guided' && (
        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t-2 border-brand-dark/10">
          <button
            type="button"
            disabled={stepIdx === 0}
            onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
            className="px-4 py-2 bg-white border-2 border-brand-dark rounded-neo-sm text-xs font-black uppercase tracking-widest flex items-center gap-1 disabled:opacity-30 shadow-[3px_3px_0px_0px_#330C2F]"
          >
            <ChevronLeft className="w-4 h-4" aria-hidden="true" /> Back
          </button>

          <span className="text-xs font-black uppercase tracking-widest text-brand-dark/60">
            Step {stepIdx} / {guidedSteps.length}
          </span>

          <button
            type="button"
            disabled={stepIdx >= guidedSteps.length}
            onClick={() => setStepIdx((i) => Math.min(guidedSteps.length, i + 1))}
            className="px-4 py-2 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo-sm text-xs font-black uppercase tracking-widest flex items-center gap-1 disabled:opacity-30 shadow-[3px_3px_0px_0px_#330C2F]"
          >
            Next <ChevronRight className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>
      )}

      {/* Free Mode Controls */}
      {mode === 'free' && (
        <div className="p-4 bg-slate-50 border-2 border-brand-dark/20 rounded-neo-sm space-y-3">
          <div className="flex flex-wrap items-end gap-3">
            <div>
              <label className="block text-[10px] font-black uppercase tracking-widest text-brand-dark/50 mb-1">
                Operation
              </label>
              <select
                value={opKind}
                onChange={(e) => setOpKind(e.target.value as 'swap' | 'scale' | 'add')}
                className="px-3 py-2 bg-white border-2 border-brand-dark rounded-neo-sm text-xs font-bold"
              >
                <option value="add">Add multiple (R_i ← R_i + k·R_j)</option>
                <option value="scale">Scale row (R_i ← k·R_i)</option>
                <option value="swap">Swap rows (R_i ↔ R_j)</option>
              </select>
            </div>

            <div>
              <label className="block text-[10px] font-black uppercase tracking-widest text-brand-dark/50 mb-1">
                {opKind === 'add' ? 'Target row' : 'Row'}
              </label>
              <select
                value={rowA}
                onChange={(e) => setRowA(Number(e.target.value))}
                className="px-3 py-2 bg-white border-2 border-brand-dark rounded-neo-sm text-xs font-bold"
              >
                {Array.from({ length: numRows }, (_, i) => (
                  <option key={i} value={i}>
                    R{i + 1}
                  </option>
                ))}
              </select>
            </div>

            {opKind !== 'scale' && (
              <div>
                <label className="block text-[10px] font-black uppercase tracking-widest text-brand-dark/50 mb-1">
                  {opKind === 'add' ? 'Source row' : 'With row'}
                </label>
                <select
                  value={rowB}
                  onChange={(e) => setRowB(Number(e.target.value))}
                  className="px-3 py-2 bg-white border-2 border-brand-dark rounded-neo-sm text-xs font-bold"
                >
                  {Array.from({ length: numRows }, (_, i) => (
                    <option key={i} value={i}>
                      R{i + 1}
                    </option>
                  ))}
                </select>
              </div>
            )}

            {opKind !== 'swap' && (
              <div>
                <label className="block text-[10px] font-black uppercase tracking-widest text-brand-dark/50 mb-1">
                  Factor k
                </label>
                <input
                  type="text"
                  value={factorText}
                  onChange={(e) => setFactorText(e.target.value)}
                  placeholder="e.g. -1/2"
                  className="w-24 px-3 py-2 bg-white border-2 border-brand-dark rounded-neo-sm text-xs font-code font-bold"
                />
              </div>
            )}

            <button
              type="button"
              onClick={handleApplyFreeOp}
              className="px-4 py-2 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo-sm text-xs font-black uppercase tracking-widest shadow-[3px_3px_0px_0px_#330C2F]"
            >
              Apply
            </button>

            <button
              type="button"
              disabled={freeOps.length === 0}
              onClick={() => setFreeOps((prev) => prev.slice(0, -1))}
              aria-label="Undo last row operation"
              className="px-3 py-2 bg-white border-2 border-brand-dark rounded-neo-sm text-xs font-black uppercase tracking-widest flex items-center gap-1 disabled:opacity-30"
            >
              <Undo2 className="w-3.5 h-3.5" aria-hidden="true" /> Undo
            </button>
          </div>
          {opError && <p className="text-xs font-bold text-red-700">{opError}</p>}
        </div>
      )}
    </div>
  );
}
