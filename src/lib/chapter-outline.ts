export interface OutlineItem {
  id: string;
  label: string;
  kind: 'block' | 'callout' | 'visualizer';
  minutesAfter: number;
}

function countWordsInValue(value: unknown): number {
  if (typeof value === 'string') {
    return value.trim().split(/\s+/).filter(Boolean).length;
  }
  if (Array.isArray(value)) {
    return value.reduce((sum, item) => sum + countWordsInValue(item), 0);
  }
  if (value && typeof value === 'object') {
    return Object.values(value as Record<string, unknown>).reduce<number>(
      (sum, v) => sum + countWordsInValue(v),
      0
    );
  }
  return 0;
}

/**
 * F6: Builds the in-chapter Understand outline from block titles + callout labels,
 * and estimates total + remaining read time (~200 wpm + 1 min per visualizer).
 */
export function buildChapterOutline(blocks: unknown[] | undefined): {
  items: OutlineItem[];
  totalMinutes: number;
} {
  if (!Array.isArray(blocks) || blocks.length === 0) {
    return { items: [], totalMinutes: 1 };
  }

  let cumulativeMinutes = 0;
  const rawItems: Array<{ id: string; label: string; kind: OutlineItem['kind']; atMin: number }> = [];

  for (const raw of blocks) {
    if (!raw || typeof raw !== 'object') continue;
    const b = raw as {
      id?: string;
      type?: string;
      title?: string;
      content?: unknown;
      data?: Record<string, unknown>;
    };

    const words = countWordsInValue(b.content) + countWordsInValue(b.data?.body) + countWordsInValue(b.data?.points);
    const isVisualizer = b.type === 'visualizer';
    const blockMinutes = words / 200 + (isVisualizer ? 1 : 0);

    if (b.id) {
      if (b.type === 'callout' && b.data && typeof b.data.label === 'string' && b.data.label.trim()) {
        rawItems.push({
          id: b.id,
          label: b.data.label.trim(),
          kind: 'callout',
          atMin: cumulativeMinutes,
        });
      } else if (typeof b.title === 'string' && b.title.trim()) {
        rawItems.push({
          id: b.id,
          label: b.title.trim(),
          kind: isVisualizer ? 'visualizer' : 'block',
          atMin: cumulativeMinutes,
        });
      }
    }

    cumulativeMinutes += blockMinutes;
  }

  const totalMinutes = Math.max(1, Math.ceil(cumulativeMinutes));
  const items: OutlineItem[] = rawItems.map((it) => ({
    id: it.id,
    label: it.label,
    kind: it.kind,
    minutesAfter: Math.max(1, Math.ceil(totalMinutes - it.atMin)),
  }));

  return { items, totalMinutes };
}
