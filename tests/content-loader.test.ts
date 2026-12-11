import { describe, it, expect, afterEach } from 'vitest';
import fs from 'fs';
import path from 'path';
import { CONTENT_ROOT } from '../src/lib/fs-utils';
import { getAllModules, getChapterById, getLocalChapterBySlug } from '../src/lib/content-loader';

const TMP_MODULE_DIR = path.join(CONTENT_ROOT, 'zz-tmp');
const ORIGINAL_NODE_ENV = process.env.NODE_ENV;
const ORIGINAL_SHOW_TEST = process.env.NEXT_PUBLIC_SHOW_TEST_CONTENT;

function restoreEnv() {
  const env = process.env as Record<string, string | undefined>;
  if (ORIGINAL_NODE_ENV === undefined) delete env.NODE_ENV;
  else env.NODE_ENV = ORIGINAL_NODE_ENV;

  if (ORIGINAL_SHOW_TEST === undefined) delete env.NEXT_PUBLIC_SHOW_TEST_CONTENT;
  else env.NEXT_PUBLIC_SHOW_TEST_CONTENT = ORIGINAL_SHOW_TEST;
}

describe('content-loader module discovery', () => {
  afterEach(() => {
    restoreEnv();
    if (fs.existsSync(TMP_MODULE_DIR)) {
      fs.rmSync(TMP_MODULE_DIR, { recursive: true, force: true });
    }
  });

  it('discovers modules automatically and sorts them by config.order', () => {
    const modules = getAllModules();
    const ids = modules.map((m) => m.id);
    expect(ids).not.toContain('demo'); // removed with the legacy content
    expect(ids).toContain('linear-algebra');
    expect(ids).toContain('test-lab');

    const orders = modules.map((m) => m.order);
    const sorted = [...orders].sort((a, b) => a - b);
    expect(orders).toEqual(sorted);
  });

  it('picks up a new module folder without code changes', () => {
    fs.mkdirSync(TMP_MODULE_DIR, { recursive: true });
    fs.writeFileSync(
      path.join(TMP_MODULE_DIR, 'config.json'),
      JSON.stringify({
        id: 'zz-tmp',
        slug: 'zz-tmp',
        order: 50,
        title: 'Temporary Discovery Check',
        chapters: [],
      }),
      'utf8'
    );

    const modules = getAllModules();
    const ids = modules.map((m) => m.id);
    expect(ids).toContain('zz-tmp');
    // Order 50 sits between linear-algebra (1) and test-lab (999)
    expect(ids.indexOf('linear-algebra')).toBeLessThan(ids.indexOf('zz-tmp'));
    expect(ids.indexOf('zz-tmp')).toBeLessThan(ids.indexOf('test-lab'));
  });

  it('hides devOnly modules in production unless NEXT_PUBLIC_SHOW_TEST_CONTENT=true', () => {
    const env = process.env as Record<string, string | undefined>;
    env.NODE_ENV = 'production';
    delete env.NEXT_PUBLIC_SHOW_TEST_CONTENT;

    expect(getAllModules().map((m) => m.id)).not.toContain('test-lab');

    env.NEXT_PUBLIC_SHOW_TEST_CONTENT = 'true';
    expect(getAllModules().map((m) => m.id)).toContain('test-lab');
  });

  it('loads a chapter by id via getChapterById', () => {
    const byId = getChapterById('test-pipeline');
    const bySlug = getLocalChapterBySlug('00-pipeline-test');

    expect(byId).not.toBeNull();
    expect(byId?._id).toBe('test-pipeline');
    expect(byId?.quiz.questions).toEqual(bySlug?.quiz.questions);
    expect(getChapterById('does-not-exist')).toBeNull();
  });
});
