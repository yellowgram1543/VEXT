import fs from 'fs'
import path from 'path'
import { execSync } from 'child_process'

function loadEnvFile(filePath: string): Record<string, string> {
  if (!fs.existsSync(filePath)) return {}
  const vars: Record<string, string> = {}
  for (const rawLine of fs.readFileSync(filePath, 'utf8').split(/\r?\n/)) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const eq = line.indexOf('=')
    if (eq === -1) continue
    const key = line.slice(0, eq).trim()
    let value = line.slice(eq + 1).trim()
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1)
    }
    vars[key] = value
  }
  return vars
}

export default function globalSetup() {
  const envTestPath = path.resolve(process.cwd(), '.env.test')
  const fileVars = loadEnvFile(envTestPath)
  const databaseUrl = process.env.DATABASE_URL || fileVars.DATABASE_URL || 'file:./test.db'

  if (!databaseUrl.includes('test.db')) {
    throw new Error(
      `Refusing to reset non-test database in globalSetup. DATABASE_URL="${databaseUrl}" must point to test.db.`
    )
  }

  execSync('npx prisma migrate reset --force --skip-seed --skip-generate', {
    stdio: 'inherit',
    env: {
      ...process.env,
      ...fileVars,
      DATABASE_URL: databaseUrl,
    },
  })
}
