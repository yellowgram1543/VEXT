import fs from 'fs';
import path from 'path';

/**
 * FILESYSTEM UTILITIES for the Mastery Engine
 * 
 * Provides low-level access to the "Film" directory (src/content/modules).
 */

const CONTENT_ROOT = path.join(process.cwd(), 'src/content/modules');
console.log('CONTENT_ROOT:', CONTENT_ROOT);

export function getModuleConfig(moduleSlug: string) {
  const configPath = path.join(CONTENT_ROOT, moduleSlug, 'config.json');
  if (!fs.existsSync(configPath)) return null;

  try {
    const content = fs.readFileSync(configPath, 'utf8');
    return JSON.parse(content);
  } catch (e) {
    console.error(`Error reading module config [${moduleSlug}]:`, e);
    return null;
  }
}

export function getChapterContent(moduleSlug: string, chapterSlug: string) {
  const chapterPath = path.join(CONTENT_ROOT, moduleSlug, 'chapters', `${chapterSlug}.json`);
  if (!fs.existsSync(chapterPath)) return null;

  try {
    const content = fs.readFileSync(chapterPath, 'utf8');
    return JSON.parse(content);
  } catch (e) {
    console.error(`Error reading chapter content [${chapterSlug}]:`, e);
    return null;
  }
}
