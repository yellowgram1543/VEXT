'use client';

import React, { useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';
import ModuleCard from './ModuleCard';
import { Module } from '@/types';
import { groupModulesByPart } from '@/lib/curriculum-parts';

interface ModulePartsGridProps {
  modules: Module[];
  completedChapterIds: string[];
}

export default function ModulePartsGrid({
  modules,
  completedChapterIds,
}: ModulePartsGridProps) {
  const completedSet = new Set(completedChapterIds);
  const partGroups = groupModulesByPart(modules);

  const [expandedParts, setExpandedParts] = useState<Record<string, boolean>>(() => {
    const initial: Record<string, boolean> = {};
    for (const group of partGroups) {
      initial[group.part.id] = true;
    }
    return initial;
  });

  const togglePart = (partId: string) => {
    setExpandedParts((prev) => ({ ...prev, [partId]: !prev[partId] }));
  };

  return (
    <div className="space-y-6">
      {partGroups.map((group) => {
        const isOpen = Boolean(expandedParts[group.part.id]);
        const partTotals = group.modules.reduce(
          (acc, mod) => {
            const total = mod.chapterCount || mod.chapters?.length || 0;
            const done = mod.chapterIds
              ? mod.chapterIds.filter((id) => completedSet.has(id)).length
              : (mod.chapters || []).filter((ch) => completedSet.has(ch._id)).length;
            return { total: acc.total + total, done: acc.done + done };
          },
          { total: 0, done: 0 }
        );

        return (
          <section
            key={group.part.id}
            className="bg-white/60 border-3 border-brand-dark rounded-neo shadow-[4px_4px_0px_0px_#330C2F] overflow-hidden"
          >
            <button
              type="button"
              onClick={() => togglePart(group.part.id)}
              aria-expanded={isOpen}
              className="w-full px-5 py-4 flex items-center justify-between gap-4 text-left bg-[#F1D6FF]/50 hover:bg-[#F1D6FF]/80 transition-colors border-b-2 border-brand-dark/15"
            >
              <div className="flex items-center gap-3 min-w-0">
                {isOpen ? (
                  <ChevronDown className="w-5 h-5 shrink-0 text-brand-dark" />
                ) : (
                  <ChevronRight className="w-5 h-5 shrink-0 text-brand-dark" />
                )}
                <span className="font-heading font-black text-xs uppercase tracking-[0.12em] bg-brand-dark text-white px-2.5 py-1 rounded-neo-sm shrink-0">
                  {group.part.label}
                </span>
                <h3 className="font-heading font-black text-lg text-brand-dark truncate">
                  {group.part.title}
                </h3>
              </div>
              <span className="text-xs font-mono font-bold text-brand-dark/75 shrink-0 bg-white px-2.5 py-1 rounded-neo-sm border border-brand-dark/20">
                {group.modules.length} modules · {partTotals.done}/{partTotals.total} chapters
              </span>
            </button>

            {isOpen && (
              <div className="p-5 grid grid-cols-1 md:grid-cols-2 gap-6">
                {group.modules.map((module) => {
                  const totalChapters = module.chapterCount || module.chapters?.length || 0;
                  const completedCount = module.chapterIds
                    ? module.chapterIds.filter((id) => completedSet.has(id)).length
                    : (module.chapters || []).filter((ch) => completedSet.has(ch._id)).length;
                  const progressPercentage =
                    totalChapters > 0 ? (completedCount / totalChapters) * 100 : 0;

                  return (
                    <ModuleCard
                      key={module._id}
                      module={module}
                      progressPercentage={progressPercentage}
                      completedCount={completedCount}
                      totalChapters={totalChapters}
                    />
                  );
                })}
              </div>
            )}
          </section>
        );
      })}
    </div>
  );
}
