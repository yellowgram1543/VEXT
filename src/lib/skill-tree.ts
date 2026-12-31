import type { LoadedModule } from '@/lib/content-loader';
import { getModuleCode } from '@/lib/curriculum-parts';

export type SkillNodeStatus = 'locked' | 'available' | 'in-progress' | 'done';

export interface SkillNode {
  id: string;
  order: number;
  code: string;
  title: string;
  description?: string;
  prerequisites: string[];
  totalChapters: number;
  completedChapters: number;
  status: SkillNodeStatus;
  layer: number;
  row: number;
  x: number;
  y: number;
}

export interface SkillEdge {
  from: string;
  to: string;
}

export function buildSkillTree(
  modules: LoadedModule[],
  completedChapterIds: ReadonlySet<string>,
  visitedChapterIds: ReadonlySet<string>
): { nodes: SkillNode[]; edges: SkillEdge[]; width: number; height: number } {
  const nonDev = modules.filter((m) => !m.devOnly && m.id !== 'demo');
  const activeList = nonDev.length > 0 ? nonDev : modules;
  const byId = new Map(activeList.map((m) => [m.id, m]));

  // Compute completion counts per module
  const statsById = new Map<string, { total: number; done: number; visited: boolean }>();
  for (const m of activeList) {
    const chs = m.chapters || [];
    const done = chs.filter((c) => completedChapterIds.has(c._id)).length;
    const visited = chs.some((c) => visitedChapterIds.has(c._id));
    statsById.set(m.id, { total: chs.length, done, visited });
  }

  // Compute topological layer (longest prerequisite path)
  const layerMemo = new Map<string, number>();
  const visiting = new Set<string>();
  function getLayer(id: string): number {
    if (layerMemo.has(id)) return layerMemo.get(id)!;
    if (visiting.has(id)) return 0;
    visiting.add(id);
    const mod = byId.get(id);
    const prereqs = (mod?.prerequisites || []).filter((p) => byId.has(p));
    const layer =
      prereqs.length === 0 ? 0 : Math.max(...prereqs.map((p) => getLayer(p))) + 1;
    visiting.delete(id);
    layerMemo.set(id, layer);
    return layer;
  }

  for (const m of activeList) getLayer(m.id);

  // Group into columns by layer
  const byLayer = new Map<number, LoadedModule[]>();
  for (const m of activeList) {
    const l = layerMemo.get(m.id) ?? 0;
    const arr = byLayer.get(l) ?? [];
    arr.push(m);
    byLayer.set(l, arr);
  }

  const cardW = 240;
  const cardH = 124;
  const colGap = 80;
  const rowGap = 32;
  const padX = 28;
  const padY = 28;

  const nodes: SkillNode[] = [];
  const edges: SkillEdge[] = [];
  let maxLayer = 0;
  let maxRows = 1;

  for (const [layer, list] of byLayer.entries()) {
    if (layer > maxLayer) maxLayer = layer;
    if (list.length > maxRows) maxRows = list.length;

    list.forEach((m, row) => {
      const st = statsById.get(m.id)!;
      const prereqs = (m.prerequisites || []).filter((p) => byId.has(p));
      const prereqsDone = prereqs.every((pId) => {
        const ps = statsById.get(pId);
        return ps ? ps.total > 0 && ps.done >= ps.total : true;
      });

      let status: SkillNodeStatus;
      if (st.total > 0 && st.done >= st.total) {
        status = 'done';
      } else if (st.done > 0 || st.visited) {
        status = 'in-progress';
      } else if (prereqsDone) {
        status = 'available';
      } else {
        status = 'locked';
      }

      nodes.push({
        id: m.id,
        order: m.order,
        code: getModuleCode(m),
        title: m.title,
        description: m.description,
        prerequisites: prereqs,
        totalChapters: st.total,
        completedChapters: st.done,
        status,
        layer,
        row,
        x: padX + layer * (cardW + colGap),
        y: padY + row * (cardH + rowGap),
      });

      for (const p of prereqs) {
        edges.push({ from: p, to: m.id });
      }
    });
  }

  const width = Math.max(400, padX * 2 + (maxLayer + 1) * cardW + maxLayer * colGap);
  const height = Math.max(240, padY * 2 + maxRows * cardH + Math.max(0, maxRows - 1) * rowGap);

  return { nodes, edges, width, height };
}
