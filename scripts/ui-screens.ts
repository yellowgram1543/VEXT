import { chromium } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';

const BASE_URL = process.env.BASE_URL || 'http://localhost:3000';
const OUT_DIR = path.join(process.cwd(), 'docs', 'ui', 'after');

const VIEWPORTS = [
  { name: '390', width: 390, height: 844 },
  { name: '768', width: 768, height: 1024 },
  { name: '1366', width: 1366, height: 768 },
  { name: '1920', width: 1920, height: 1080 },
];

async function capture() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const browser = await chromium.launch();

  try {
    for (const vp of VIEWPORTS) {
      const context = await browser.newContext({
        viewport: { width: vp.width, height: vp.height },
      });
      const page = await context.newPage();

      // 1. Home
      await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
      await page.screenshot({ path: path.join(OUT_DIR, `${vp.name}-home.png`), fullPage: false });

      // 2. Chapter Understand (top & scrolled)
      await page.goto(`${BASE_URL}/chapters/01-norms`, { waitUntil: 'networkidle' });
      await page.screenshot({ path: path.join(OUT_DIR, `${vp.name}-chapter-understand.png`), fullPage: false });

      await page.evaluate(() => window.scrollTo(0, 1500));
      await page.waitForTimeout(300);
      await page.screenshot({ path: path.join(OUT_DIR, `${vp.name}-chapter-scrolled.png`), fullPage: false });

      // 3. Practice & Test stages (requires NEXT_PUBLIC_UNLOCK_ALL=true)
      const stepper = page.locator('[data-testid="stage-stepper"]');
      const practiceBtn = stepper.getByRole('button', { name: /Practice/i }).first();
      if (await practiceBtn.isEnabled()) {
        await practiceBtn.click();
        await page.waitForTimeout(400);
        await page.screenshot({ path: path.join(OUT_DIR, `${vp.name}-chapter-practice.png`), fullPage: false });
      }

      const testBtn = stepper.getByRole('button', { name: /Test/i }).first();
      if (await testBtn.isEnabled()) {
        await testBtn.click();
        await page.waitForTimeout(400);
        await page.screenshot({ path: path.join(OUT_DIR, `${vp.name}-chapter-test.png`), fullPage: false });
      }

      // 4. Debug components, Review, Map
      for (const route of [
        { url: '/debug/components', file: 'components' },
        { url: '/review', file: 'review' },
        { url: '/map', file: 'map' },
      ]) {
        await page.goto(`${BASE_URL}${route.url}`, { waitUntil: 'networkidle' });
        await page.screenshot({ path: path.join(OUT_DIR, `${vp.name}-${route.file}.png`), fullPage: false });
      }

      await context.close();
      console.log(`Captured ${vp.name}x${vp.height}`);
    }
  } finally {
    await browser.close();
  }
}

capture().catch((err) => {
  console.error(err);
  process.exit(1);
});
