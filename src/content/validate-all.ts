import fs from 'fs';
import path from 'path';
import { CONTENT_ROOT, listModuleDirs } from '@/lib/fs-utils';
import { ChapterSchema, ModuleConfigSchema, formatZodErrors } from './validation';

export interface ContentValidationError {
  file: string;
  fieldPath: string;
  message: string;
}

export interface ContentValidationReport {
  errors: ContentValidationError[];
  knownBadErrors: ContentValidationError[];
  checkedModules: number;
  checkedChapters: number;
}

/**
 * Legacy demo and linear-algebra chapters have pre-existing schema mismatches
 * (see docs/PHASE_1_NOTES.md). Phase 1 rule 5 forbids editing those content files,
 * so they are allowlisted here until Phase 3 rewrites/upgrades them.
 */
export const KNOWN_BAD_CONTENT: ReadonlySet<string> = new Set([
  'demo/chapters/01-ultimate-showcase.json',
  'linear-algebra/chapters/01-systems-of-equations.json',
  'linear-algebra/chapters/02-matrices.json',
  'linear-algebra/chapters/03-gaussian-elimination.json',
  'linear-algebra/chapters/04-vector-spaces.json',
  'linear-algebra/chapters/05-linear-mappings.json',
  'linear-algebra/chapters/06-affine-spaces.json',
]);

export function formatValidationError(err: ContentValidationError): string {
  return `${err.file} → ${err.fieldPath}: ${err.message}`;
}

function readJsonFile(filePath: string): { ok: true; data: unknown } | { ok: false; error: string } {
  if (!fs.existsSync(filePath)) {
    return { ok: false, error: 'File not found' };
  }
  try {
    return { ok: true, data: JSON.parse(fs.readFileSync(filePath, 'utf8')) };
  } catch (e) {
    return { ok: false, error: e instanceof Error ? e.message : String(e) };
  }
}

export function validateAllContent(options?: {
  root?: string;
  knownBad?: ReadonlySet<string>;
  checkUnreferenced?: boolean;
}): ContentValidationReport {
  const root = options?.root ?? CONTENT_ROOT;
  const knownBad = options?.knownBad ?? KNOWN_BAD_CONTENT;
  const checkUnreferenced = options?.checkUnreferenced ?? true;

  const errors: ContentValidationError[] = [];
  const knownBadErrors: ContentValidationError[] = [];
  let checkedModules = 0;
  let checkedChapters = 0;

  const record = (file: string, fieldPath: string, message: string) => {
    const entry: ContentValidationError = { file, fieldPath, message };
    if (knownBad.has(file)) {
      knownBadErrors.push(entry);
    } else {
      errors.push(entry);
    }
  };

  for (const dirName of listModuleDirs(root)) {
    checkedModules += 1;
    const relConfig = `${dirName}/config.json`;
    const absConfig = path.join(root, dirName, 'config.json');
    const parsedConfig = readJsonFile(absConfig);

    if (!parsedConfig.ok) {
      record(relConfig, '<file>', parsedConfig.error);
      continue;
    }

    const configResult = ModuleConfigSchema.safeParse(parsedConfig.data);
    if (!configResult.success) {
      for (const issue of configResult.error.issues) {
        record(relConfig, issue.path.length > 0 ? issue.path.join('.') : '<root>', issue.message);
      }
      continue;
    }

    const config = configResult.data;
    const referencedFiles = new Set<string>();

    for (const chapterRef of config.chapters) {
      checkedChapters += 1;
      const fileName = `${chapterRef.slug}.json`;
      referencedFiles.add(fileName);
      const relChapter = `${dirName}/chapters/${fileName}`;
      const absChapter = path.join(root, dirName, 'chapters', fileName);

      const parsedChapter = readJsonFile(absChapter);
      if (!parsedChapter.ok) {
        record(relChapter, '<file>', parsedChapter.error);
        continue;
      }

      const rawObj = parsedChapter.data as Record<string, unknown> | null;
      if (rawObj && typeof rawObj === 'object') {
        if (rawObj.id !== chapterRef.id) {
          record(
            relChapter,
            'id',
            `Chapter id "${String(rawObj.id)}" does not match config.json id "${chapterRef.id}"`
          );
        }
        if (rawObj.slug !== chapterRef.slug) {
          record(
            relChapter,
            'slug',
            `Chapter slug "${String(rawObj.slug)}" does not match config.json slug "${chapterRef.slug}"`
          );
        }
      }

      const chapterResult = ChapterSchema.safeParse(parsedChapter.data);
      if (!chapterResult.success) {
        for (const formatted of formatZodErrors(chapterResult.error)) {
          const sep = formatted.indexOf(': ');
          const fieldPath = sep === -1 ? '<root>' : formatted.slice(0, sep);
          const message = sep === -1 ? formatted : formatted.slice(sep + 2);
          record(relChapter, fieldPath, message);
        }
      } else {
        // Verify local `figure` assets exist under public/ (Rule B2)
        const publicDir = path.join(process.cwd(), 'public');
        const checkFigures = (blocks: unknown[] | undefined, stagePrefix: string) => {
          if (!Array.isArray(blocks)) return;
          blocks.forEach((rawBlock, idx) => {
            if (!rawBlock || typeof rawBlock !== 'object') return;
            const b = rawBlock as { type?: string; data?: { src?: string; blocks?: unknown[] } };
            if (b.type === 'figure' && typeof b.data?.src === 'string') {
              const absAsset = path.join(publicDir, b.data.src.replace(/^\//, ''));
              if (!fs.existsSync(absAsset)) {
                record(
                  relChapter,
                  `${stagePrefix}.blocks.${idx}.data.src`,
                  `Figure image not found on disk: public/${b.data.src.replace(/^\//, '')}`
                );
              }
            }
            if (b.type === 'go-deeper' && Array.isArray(b.data?.blocks)) {
              checkFigures(b.data.blocks, `${stagePrefix}.blocks.${idx}.data`);
            }
          });
        };
        checkFigures(chapterResult.data.stages.understand?.blocks, 'stages.understand');
        checkFigures(chapterResult.data.stages.reinforce?.blocks, 'stages.reinforce');
      }
    }

    if (checkUnreferenced) {
      const chaptersDir = path.join(root, dirName, 'chapters');
      if (fs.existsSync(chaptersDir)) {
        const filesOnDisk = fs
          .readdirSync(chaptersDir, { withFileTypes: true })
          .filter((e) => e.isFile() && e.name.endsWith('.json'))
          .map((e) => e.name)
          .sort();
        for (const fileName of filesOnDisk) {
          if (!referencedFiles.has(fileName)) {
            record(
              `${dirName}/chapters/${fileName}`,
              '<file>',
              `Unreferenced chapter file (not listed in ${relConfig})`
            );
          }
        }
      }
    }
  }

  return { errors, knownBadErrors, checkedModules, checkedChapters };
}
