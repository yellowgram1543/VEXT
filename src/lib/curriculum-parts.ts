export type CurriculumPartId = 'A' | 'B' | 'C' | 'D' | 'E' | 'F';

export interface CurriculumPartMeta {
  id: CurriculumPartId;
  label: string;
  title: string;
}

export const CURRICULUM_PARTS: Record<CurriculumPartId, CurriculumPartMeta> = {
  A: { id: 'A', label: 'Part A', title: 'Math for ML' },
  B: { id: 'B', label: 'Part B', title: 'Classical ML' },
  C: { id: 'C', label: 'Part C', title: 'Deep Learning Foundations' },
  D: { id: 'D', label: 'Part D', title: 'Language' },
  E: { id: 'E', label: 'Part E', title: 'Transformers' },
  F: { id: 'F', label: 'Part F', title: 'Reinforcement Learning' },
};

const PART_ORDER: CurriculumPartId[] = ['A', 'B', 'C', 'D', 'E', 'F'];

interface ModulePartMapping {
  part: CurriculumPartId;
  code: string;
  partOrder: number;
}

/**
 * Fallback mapping from module id/slug to its curriculum Part and Code
 * (mirrors docs/CURRICULUM.md) for configs that don't specify part/code yet.
 */
const MODULE_PART_MAP: Record<string, ModulePartMapping> = {
  // Part A: Math for ML
  'linear-algebra': { part: 'A', code: 'A1', partOrder: 1 },
  'analytic-geometry': { part: 'A', code: 'A2', partOrder: 2 },
  'matrix-decompositions': { part: 'A', code: 'A3', partOrder: 3 },
  'vector-calculus': { part: 'A', code: 'A4', partOrder: 4 },
  probability: { part: 'A', code: 'A5', partOrder: 5 },
  optimization: { part: 'A', code: 'A6', partOrder: 6 },
  'math-for-ai': { part: 'A', code: 'A7', partOrder: 7 },

  // Part B: Classical ML
  'ml-foundations': { part: 'B', code: 'B1', partOrder: 1 },
  'linear-models': { part: 'B', code: 'B2', partOrder: 2 },
  classification: { part: 'B', code: 'B3', partOrder: 3 },
  ensembles: { part: 'B', code: 'B4', partOrder: 4 },
  unsupervised: { part: 'B', code: 'B5', partOrder: 5 },
  'feature-engineering': { part: 'B', code: 'B6', partOrder: 6 },
  'practical-ml': { part: 'B', code: 'B6', partOrder: 6 },
  'applied-ml': { part: 'B', code: 'B7', partOrder: 7 },

  // Part C: Deep Learning Foundations
  'neural-networks': { part: 'C', code: 'C1', partOrder: 1 },
  'training-deep-nets': { part: 'C', code: 'C2', partOrder: 2 },
  'pytorch-practice': { part: 'C', code: 'C3', partOrder: 3 },

  // Part D: Language
  'text-and-words': { part: 'D', code: 'D1', partOrder: 1 },
  'sequence-models': { part: 'D', code: 'D2', partOrder: 2 },
  'sentence-structure': { part: 'D', code: 'D3', partOrder: 3 },
  'language-understanding': { part: 'D', code: 'D4', partOrder: 4 },
  conversation: { part: 'D', code: 'D5', partOrder: 5 },

  // Part E: Transformers
  'transformer-core': { part: 'E', code: 'E1', partOrder: 1 },
  'model-families': { part: 'E', code: 'E2', partOrder: 2 },
  'efficient-transformers': { part: 'E', code: 'E3', partOrder: 3 },

  // Part F: Reinforcement Learning
  'rl-foundations': { part: 'F', code: 'F1', partOrder: 1 },
  'policy-gradients': { part: 'F', code: 'F2', partOrder: 2 },
  'rl-for-language-models': { part: 'F', code: 'F3', partOrder: 3 },
  'rl-electives': { part: 'F', code: 'F4', partOrder: 4 },
};

export interface ModuleLike {
  _id?: string;
  id?: string;
  order: number;
  part?: CurriculumPartId;
  code?: string;
  devOnly?: boolean;
}

function getModuleKey(mod: ModuleLike): string {
  return mod._id || mod.id || '';
}

export function getModuleCode(mod: ModuleLike): string {
  if (mod.code) return mod.code;
  if (mod.order === 0) return 'D0';
  if (mod.devOnly || mod.order === 999) return 'DEV';
  const mapped = MODULE_PART_MAP[getModuleKey(mod)];
  if (mapped) return mapped.code;
  const part = mod.part ?? 'A';
  return `${part}${mod.order}`;
}

export function getModulePart(mod: ModuleLike): CurriculumPartId {
  if (mod.part && mod.part in CURRICULUM_PARTS) return mod.part;
  const mapped = MODULE_PART_MAP[getModuleKey(mod)];
  if (mapped) return mapped.part;
  return 'A';
}

export function getModulePartOrder(mod: ModuleLike): number {
  const mapped = MODULE_PART_MAP[getModuleKey(mod)];
  if (mapped) return mapped.partOrder;
  const code = getModuleCode(mod);
  const match = /^[A-F](\d+)$/.exec(code);
  if (match) return Number(match[1]);
  return mod.order;
}

export interface PartGroup<T extends ModuleLike> {
  part: CurriculumPartMeta;
  modules: T[];
}

export function groupModulesByPart<T extends ModuleLike>(modules: T[]): PartGroup<T>[] {
  const buckets: Record<CurriculumPartId, T[]> = {
    A: [],
    B: [],
    C: [],
    D: [],
    E: [],
    F: [],
  };

  for (const mod of modules) {
    const partId = getModulePart(mod);
    buckets[partId].push(mod);
  }

  return PART_ORDER.filter((partId) => buckets[partId].length > 0).map((partId) => ({
    part: CURRICULUM_PARTS[partId],
    modules: buckets[partId],
  }));
}
