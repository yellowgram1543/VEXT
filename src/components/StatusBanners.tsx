'use client';

import React, { useState } from 'react';
import { X, ChevronRight, ChevronDown, AlertTriangle } from 'lucide-react';

const DB_BANNER_DISMISS_KEY = 'vext-dismissed-db-banner';

export function StatusBanners({ dbUnreachable }: { dbUnreachable: boolean }) {
  const [dismissed, setDismissed] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    try {
      return sessionStorage.getItem(DB_BANNER_DISMISS_KEY) === 'true';
    } catch {
      return false;
    }
  });

  if (!dbUnreachable || dismissed) return null;

  const handleDismiss = () => {
    setDismissed(true);
    try {
      sessionStorage.setItem(DB_BANNER_DISMISS_KEY, 'true');
    } catch {
      // ignore storage errors
    }
  };

  return (
    <div
      role="status"
      className="my-4 bg-amber-50 border-3 border-amber-600 rounded-neo px-4 py-2.5 text-xs font-bold text-amber-950 shadow-[4px_4px_0px_0px_#92400e] flex items-center justify-between gap-3"
    >
      <span className="line-clamp-2">
        Progress can&apos;t be saved right now — database is unreachable.
      </span>
      <button
        type="button"
        onClick={handleDismiss}
        aria-label="Dismiss notice"
        className="min-w-[36px] min-h-[36px] flex items-center justify-center rounded hover:bg-amber-200/60 text-amber-900 shrink-0"
      >
        <X className="w-4 h-4" />
      </button>
    </div>
  );
}

export function DevContentErrorsBanner({ errors }: { errors: string[] }) {
  const [expanded, setExpanded] = useState(false);

  if (!errors || errors.length === 0) return null;

  return (
    <div role="alert" className="reading-col mt-4">
      <div className="bg-red-50 border-2 border-red-600 rounded-neo px-4 py-2 text-red-950">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="w-full min-h-[36px] flex items-center justify-between gap-2 text-xs font-black text-red-800"
        >
          <span className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-red-600 shrink-0" />
            <span>Content errors ({errors.length})</span>
          </span>
          {expanded ? (
            <ChevronDown className="w-4 h-4 shrink-0" />
          ) : (
            <ChevronRight className="w-4 h-4 shrink-0" />
          )}
        </button>

        {expanded && (
          <ul className="mt-2 pt-2 border-t border-red-200 list-disc pl-5 space-y-1 text-xs font-mono">
            {errors.map((err, i) => (
              <li key={i}>{err}</li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
