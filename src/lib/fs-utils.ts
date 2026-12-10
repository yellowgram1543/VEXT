import fs from 'fs';
import path from 'path';

/**
 * FILESYSTEM UTILITIES for the Mastery Engine
 *
 * Provides low-level access to the "Film" directory (src/content/modules).
 */

export const CONTENT_ROOT = path.join(process.cwd(), 'src/content/modules');

export interface RawChapterRef {
  id: string;
  slug: string;
  title: string;
}

export interface RawModuleConfig {
  id: string;
  slug: string;
  order: number;
  title: string;
  description?: string;
  devOnly?: boolean;
  prerequisites?: string[];
  chapters?: RawChapterRef[];
}

export function listModuleDirs(root: string = CONTENT_ROOT): string[] {
  if (!fs.existsSync(root)) return [];

  return fs
    .readdirSync(root, { withFileTypes: true })
    .filter((entry) => entry.isDirectory() && fs.existsSync(path.join(root, entry.name, 'config.json')))
    .map((entry) => entry.name)
    .sort();
}

export function listChapterFiles(moduleDir: string, root: string = CONTENT_ROOT): string[] {
  const chaptersDir = path.join(root, moduleDir, 'chapters');
  if (!fs.existsSync(chaptersDir)) return [];

  return fs
    .readdirSync(chaptersDir, { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith('.json'))
    .map((entry) => entry.name)
    .sort();
}

export function getModuleConfig(moduleSlug: string, root: string = CONTENT_ROOT): RawModuleConfig | null {
  const configPath = path.join(root, moduleSlug, 'config.json');
  if (!fs.existsSync(configPath)) return null;

  try {
    const content = fs.readFileSync(configPath, 'utf8');
    return JSON.parse(content) as RawModuleConfig;
  } catch (e) {
    console.error(`Error reading module config [${moduleSlug}]:`, e);
    return null;
  }
}

export function getChapterContent(
  moduleSlug: string,
  chapterSlug: string,
  root: string = CONTENT_ROOT
): Record<string, unknown> | null {
  const chapterPath = path.join(root, moduleSlug, 'chapters', `${chapterSlug}.json`);
  if (!fs.existsSync(chapterPath)) return null;

  try {
    const content = fs.readFileSync(chapterPath, 'utf8');
    return JSON.parse(content) as Record<string, unknown>;
  } catch (e) {
    console.error(`Error reading chapter content [${chapterSlug}]:`, e);
    return null;
  }
}
