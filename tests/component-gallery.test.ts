import { describe, it, expect } from 'vitest';
import fs from 'fs';
import path from 'path';
import { ChapterSchema } from '@/content/validation';
import { BLOCK_TYPES, VISUALIZER_LENSES } from '@/content/registry-keys';
import { getLocalChapterBySlug } from '@/lib/content-loader';
import { toPublicChapter } from '@/lib/public-chapter';
import type { Topic } from '@/types';

describe('Component gallery chapter (C0.6)', () => {
  const galleryPath = path.join(
    process.cwd(),
    'src/content/modules/test-lab/chapters/02-component-gallery.json'
  );
  const rawJson = JSON.parse(fs.readFileSync(galleryPath, 'utf8'));

  it('passes strict ChapterSchema validation', () => {
    const result = ChapterSchema.safeParse(rawJson);
    if (!result.success) {
      throw new Error(JSON.stringify(result.error.issues, null, 2));
    }
    expect(result.success).toBe(true);
  });

  it('includes every registered BLOCK_TYPE and every registered VISUALIZER_LENS', () => {
    const allBlocks: Array<{ type: string; data?: { lens?: string } }> = [
      ...(rawJson.stages.understand.blocks || []),
      ...(rawJson.stages.reinforce.blocks || []),
    ];

    const seenBlockTypes = new Set(allBlocks.map((b) => b.type));
    for (const blockType of BLOCK_TYPES) {
      expect(seenBlockTypes.has(blockType), `Missing block type "${blockType}" in gallery`).toBe(
        true
      );
    }

    const seenLenses = new Set(
      allBlocks
        .filter((b) => b.type === 'visualizer' && typeof b.data?.lens === 'string')
        .map((b) => b.data!.lens!)
    );
    for (const lens of VISUALIZER_LENSES) {
      expect(seenLenses.has(lens), `Missing visualizer lens "${lens}" in gallery`).toBe(true);
    }
  });

  it('includes a valid image-analysis quiz question whose SVG asset exists under public/', () => {
    const imageQ = (
      rawJson.stages.quiz.questions as Array<{ type: string; image?: string }>
    ).find((q) => q.type === 'image-analysis');
    expect(imageQ).toBeDefined();
    expect(imageQ?.image).toBeTruthy();

    const assetPath = path.join(process.cwd(), 'public', imageQ!.image!.replace(/^\//, ''));
    expect(fs.existsSync(assetPath)).toBe(true);
  });

  it('strips all graded secrets when passed through toPublicChapter', () => {
    const loaded = getLocalChapterBySlug('02-component-gallery') as unknown as Topic;
    expect(loaded).not.toBeNull();
    const pub = toPublicChapter(loaded);
    expect(JSON.stringify(pub.quiz)).not.toContain('"correctAnswer"');
    expect(JSON.stringify(pub.practice)).not.toContain('"solution"');
    expect(JSON.stringify(pub.apply)).not.toContain('"tests"');
  });
});
