'use client';

import React, { createContext, useContext, useMemo } from 'react';

export interface GlossaryEntry {
  term: string;
  definition: string;
  latex?: string;
}

const GlossaryContext = createContext<Map<string, GlossaryEntry>>(new Map());

export function GlossaryProvider({
  terms = [],
  children,
}: {
  terms?: GlossaryEntry[];
  children: React.ReactNode;
}) {
  const map = useMemo(() => {
    const m = new Map<string, GlossaryEntry>();
    for (const entry of terms) {
      if (entry?.term) {
        m.set(entry.term.toLowerCase().trim(), entry);
      }
    }
    return m;
  }, [terms]);

  return <GlossaryContext.Provider value={map}>{children}</GlossaryContext.Provider>;
}

export function useGlossaryLookup(term: string): GlossaryEntry | undefined {
  const map = useContext(GlossaryContext);
  return map.get(term.toLowerCase().trim());
}
