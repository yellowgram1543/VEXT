'use client';

import React, { useState } from 'react';
import { GripVertical, ArrowUp, ArrowDown, CheckCircle2, XCircle } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';

export interface ReorderableListProps {
  /** Display strings indexed by item index `0..items.length-1`. */
  items: string[];
  /** Current permutation of item indices `0..items.length-1`. */
  order: number[];
  onChange: (nextOrder: number[]) => void;
  disabled?: boolean;
  /** Optional per-position correctness map (pos -> boolean) after checking. */
  positionStatus?: Record<number, boolean>;
}

/**
 * Accessible drag-and-drop + tap-to-swap + keyboard (Space + ArrowUp/ArrowDown)
 * reorderable list shared by B10 `drag-order` and Q1 quiz `ordering`.
 */
export default function ReorderableList({
  items,
  order,
  onChange,
  disabled = false,
  positionStatus,
}: ReorderableListProps) {
  const [draggedPos, setDraggedPos] = useState<number | null>(null);
  const [pickedPos, setPickedPos] = useState<number | null>(null);

  const movePosition = (fromPos: number, toPos: number) => {
    if (
      disabled ||
      fromPos === toPos ||
      fromPos < 0 ||
      toPos < 0 ||
      fromPos >= order.length ||
      toPos >= order.length
    ) {
      return;
    }
    const next = [...order];
    const [moved] = next.splice(fromPos, 1);
    next.splice(toPos, 0, moved);
    onChange(next);
  };

  const handleTap = (pos: number) => {
    if (disabled) return;
    if (pickedPos === null) {
      setPickedPos(pos);
    } else if (pickedPos === pos) {
      setPickedPos(null);
    } else {
      movePosition(pickedPos, pos);
      setPickedPos(null);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent, pos: number) => {
    if (disabled) return;
    if (e.key === ' ' || e.key === 'Enter') {
      e.preventDefault();
      handleTap(pos);
    } else if (e.key === 'ArrowUp' && pos > 0) {
      e.preventDefault();
      movePosition(pos, pos - 1);
      if (pickedPos === pos) setPickedPos(pos - 1);
    } else if (e.key === 'ArrowDown' && pos < order.length - 1) {
      e.preventDefault();
      movePosition(pos, pos + 1);
      if (pickedPos === pos) setPickedPos(pos + 1);
    } else if (e.key === 'Escape') {
      setPickedPos(null);
    }
  };

  return (
    <div className="space-y-2.5">
      <p className="text-[10px] font-black uppercase tracking-widest text-brand-dark/50">
        Drag to reorder, tap two items to move, or use Space + Arrow keys
      </p>
      <ol className="space-y-2.5" aria-label="Reorderable items">
        {order.map((itemIdx, pos) => {
          const isPicked = pickedPos === pos;
          const status = positionStatus?.[pos];

          return (
            <li
              key={`${itemIdx}-${pos}`}
              draggable={!disabled}
              onDragStart={() => setDraggedPos(pos)}
              onDragOver={(e) => {
                if (!disabled) e.preventDefault();
              }}
              onDrop={(e) => {
                e.preventDefault();
                if (draggedPos !== null) {
                  movePosition(draggedPos, pos);
                }
                setDraggedPos(null);
              }}
              onDragEnd={() => setDraggedPos(null)}
              tabIndex={disabled ? -1 : 0}
              onClick={() => handleTap(pos)}
              onKeyDown={(e) => handleKeyDown(e, pos)}
              aria-grabbed={isPicked}
              className={cn(
                'p-3.5 sm:p-4 border-3 rounded-neo-sm flex items-center gap-3 transition-all select-none focus:outline-none focus-visible:ring-3 focus-visible:ring-[#7B287D]',
                disabled ? 'cursor-default' : 'cursor-grab active:cursor-grabbing',
                status === true
                  ? 'bg-green-50 border-green-700 text-green-950'
                  : status === false
                    ? 'bg-red-50 border-red-600 text-red-950'
                    : isPicked
                      ? 'bg-[#F1D6FF] border-[#7B287D] shadow-[4px_4px_0px_0px_#7B287D]'
                      : 'bg-white border-brand-dark shadow-[3px_3px_0px_0px_#330C2F] hover:bg-slate-50'
              )}
            >
              <GripVertical className="w-4 h-4 text-brand-dark/35 shrink-0" aria-hidden="true" />
              <span className="w-6 h-6 rounded-full bg-[#330C2F] text-white text-xs font-black flex items-center justify-center shrink-0">
                {pos + 1}
              </span>
              <div className="flex-1 min-w-0 text-sm font-bold text-brand-dark">
                <RichText text={items[itemIdx] ?? ''} />
              </div>

              {status === true && (
                <CheckCircle2 className="w-4 h-4 text-green-700 shrink-0" aria-label="Correct position" />
              )}
              {status === false && (
                <XCircle className="w-4 h-4 text-red-600 shrink-0" aria-label="Misplaced item" />
              )}

              {!disabled && (
                <div className="flex items-center gap-1 shrink-0" onClick={(e) => e.stopPropagation()}>
                  <button
                    type="button"
                    disabled={pos === 0}
                    onClick={() => movePosition(pos, pos - 1)}
                    aria-label={`Move item ${pos + 1} up`}
                    className="p-1.5 border-2 border-brand-dark/20 rounded hover:border-brand-dark disabled:opacity-25 bg-white"
                  >
                    <ArrowUp className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    disabled={pos === order.length - 1}
                    onClick={() => movePosition(pos, pos + 1)}
                    aria-label={`Move item ${pos + 1} down`}
                    className="p-1.5 border-2 border-brand-dark/20 rounded hover:border-brand-dark disabled:opacity-25 bg-white"
                  >
                    <ArrowDown className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
