import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';

const dbUrl = process.env.DATABASE_URL || '';
const isPostgres =
  dbUrl.startsWith('postgres://') ||
  dbUrl.startsWith('postgresql://') ||
  dbUrl.startsWith('prisma+postgres://');

const schemaPath = path.join(process.cwd(), 'prisma', 'schema.prisma');

function run(cmd) {
  console.log(`[vercel-prepare-db] $ ${cmd}`);
  execSync(cmd, { stdio: 'inherit' });
}

if (isPostgres) {
  console.log('[vercel-prepare-db] Postgres DATABASE_URL detected — configuring Prisma for postgresql.');
  const raw = fs.readFileSync(schemaPath, 'utf8');
  const updated = raw.replace(/provider\s*=\s*"sqlite"/, 'provider = "postgresql"');
  if (updated !== raw) {
    fs.writeFileSync(schemaPath, updated, 'utf8');
  }
  run('npx prisma generate');
  run('npx prisma db push --skip-generate');
} else {
  console.log('[vercel-prepare-db] Using SQLite schema.');
  run('npx prisma generate');
}
