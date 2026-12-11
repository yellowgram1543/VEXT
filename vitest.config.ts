import { configDefaults, defineConfig } from 'vitest/config'
import path from 'path'

export default defineConfig({
  test: {
    environment: 'node',
    globals: true,
    exclude: [...configDefaults.exclude, '.next/**', 'tests/e2e/**'],
    globalSetup: ['./tests/setup/global-setup.ts'],
    fileParallelism: false,
    env: {
      DATABASE_URL: process.env.DATABASE_URL || 'file:./test.db',
      UNLOCK_ALL: 'false',
      NEXT_PUBLIC_UNLOCK_ALL: 'false',
    },
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
})
