import Link from 'next/link';
import { ArrowLeft, Map as MapIcon, Lock, CheckCircle2, Play, Sparkles } from 'lucide-react';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { getAllModules } from '@/lib/content-loader';
import { buildSkillTree, type SkillNodeStatus } from '@/lib/skill-tree';
import { cn } from '@/lib/utils';

export const dynamic = 'force-dynamic';

const STATUS_STYLE: Record<SkillNodeStatus, { card: string; badge: string; label: string }> = {
  done: {
    card: 'bg-emerald-50 border-emerald-700',
    badge: 'bg-emerald-600 text-white',
    label: 'Done',
  },
  'in-progress': {
    card: 'bg-[#F1D6FF] border-brand-dark',
    badge: 'bg-[#7B287D] text-white',
    label: 'In Progress',
  },
  available: {
    card: 'bg-white border-brand-dark',
    badge: 'bg-[#A7C7E7] text-brand-dark',
    label: 'Available',
  },
  locked: {
    card: 'bg-slate-100 border-slate-400 opacity-75',
    badge: 'bg-slate-300 text-slate-700',
    label: 'Locked',
  },
};

export default async function SkillTreePage() {
  const userId = await getCurrentUserId();
  const progressRows = await prisma.progress.findMany({
    where: { userId },
    select: { chapterId: true, completedAt: true },
  });

  const completedIds = new Set(progressRows.filter((r) => r.completedAt).map((r) => r.chapterId));
  const visitedIds = new Set(progressRows.map((r) => r.chapterId));

  const modules = getAllModules();
  const tree = buildSkillTree(modules, completedIds, visitedIds);
  const nodeMap = new Map(tree.nodes.map((n) => [n.id, n]));

  const cardW = 240;
  const cardH = 124;

  return (
    <main className="min-h-screen bg-background py-10 px-4 sm:px-6 lg:px-8">
      <div className="max-w-6xl mx-auto space-y-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs font-black uppercase tracking-widest text-[#7B287D]">
              <MapIcon className="w-4 h-4" /> Curriculum Graph
            </div>
            <h1 className="text-3xl sm:text-4xl font-heading font-black text-brand-dark uppercase tracking-tight">
              Skill Tree Map
            </h1>
          </div>
          <Link
            href="/"
            className="px-4 py-2 bg-white border-2 border-brand-dark rounded-neo text-xs font-black uppercase flex items-center gap-1.5 shadow-[3px_3px_0px_0px_#330C2F]"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> Dashboard
          </Link>
        </div>

        {/* Legend */}
        <div className="flex flex-wrap gap-2 text-xs font-black uppercase">
          {(['done', 'in-progress', 'available', 'locked'] as const).map((st) => (
            <span
              key={st}
              className={cn(
                'px-3 py-1 border-2 border-brand-dark rounded-neo',
                STATUS_STYLE[st].badge
              )}
            >
              {STATUS_STYLE[st].label}
            </span>
          ))}
        </div>

        {/* DAG Canvas */}
        <div className="bg-white border-3 border-brand-dark rounded-neo p-4 shadow-[8px_8px_0px_0px_#330C2F] overflow-x-auto">
          <div
            className="relative"
            style={{ width: `${tree.width}px`, height: `${tree.height}px` }}
          >
            {/* Prerequisite Arrows */}
            <svg
              width={tree.width}
              height={tree.height}
              className="absolute inset-0 pointer-events-none"
            >
              <defs>
                <marker
                  id="skill-arrow"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#330C2F" />
                </marker>
              </defs>
              {tree.edges.map((e) => {
                const from = nodeMap.get(e.from);
                const to = nodeMap.get(e.to);
                if (!from || !to) return null;
                const x1 = from.x + cardW;
                const y1 = from.y + cardH / 2;
                const x2 = to.x - 4;
                const y2 = to.y + cardH / 2;
                const midX = (x1 + x2) / 2;
                return (
                  <path
                    key={`${e.from}->${e.to}`}
                    d={`M ${x1},${y1} C ${midX},${y1} ${midX},${y2} ${x2},${y2}`}
                    fill="none"
                    stroke="#330C2F"
                    strokeWidth={2.5}
                    markerEnd="url(#skill-arrow)"
                  />
                );
              })}
            </svg>

            {/* Module Nodes */}
            {tree.nodes.map((node) => {
              const st = STATUS_STYLE[node.status];
              return (
                <Link
                  key={node.id}
                  href={`/modules/${node.id}`}
                  style={{
                    left: `${node.x}px`,
                    top: `${node.y}px`,
                    width: `${cardW}px`,
                    height: `${cardH}px`,
                  }}
                  className={cn(
                    'absolute p-4 border-3 rounded-neo shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all flex flex-col justify-between',
                    st.card
                  )}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-black uppercase text-slate-500">
                      Module {node.order}
                    </span>
                    <span
                      className={cn(
                        'px-2 py-0.5 text-[9px] font-black uppercase rounded border border-brand-dark flex items-center gap-1',
                        st.badge
                      )}
                    >
                      {node.status === 'done' && <CheckCircle2 className="w-2.5 h-2.5" />}
                      {node.status === 'in-progress' && <Sparkles className="w-2.5 h-2.5" />}
                      {node.status === 'available' && <Play className="w-2.5 h-2.5" />}
                      {node.status === 'locked' && <Lock className="w-2.5 h-2.5" />}
                      {st.label}
                    </span>
                  </div>

                  <div className="font-heading font-black text-sm text-brand-dark leading-tight line-clamp-2">
                    {node.title}
                  </div>

                  <div className="text-[10px] font-mono font-bold text-slate-600">
                    {node.completedChapters}/{node.totalChapters} chapters
                  </div>
                </Link>
              );
            })}
          </div>
        </div>
      </div>
    </main>
  );
}
