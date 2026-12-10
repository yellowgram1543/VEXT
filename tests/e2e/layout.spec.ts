import { test, expect } from '@playwright/test';

const VIEWPORTS = [
  { width: 390, height: 844 },
  { width: 768, height: 1024 },
  { width: 1366, height: 768 },
  { width: 1920, height: 1080 },
];

const ROUTES = [
  '/',
  '/chapters/01-norms',
  '/debug/practice',
  '/debug/quiz',
  '/debug/components',
  '/review',
  '/map',
];

for (const vp of VIEWPORTS) {
  test.describe(`Layout invariants at ${vp.width}x${vp.height}`, () => {
    test.use({ viewport: { width: vp.width, height: vp.height } });

    for (const route of ROUTES) {
      test(`${route} has no overflow, >=12px text, <=1 DB banner, non-wrapping stepper`, async ({
        page,
      }) => {
        await page.goto(route, { waitUntil: 'domcontentloaded' });
        await page.waitForTimeout(300);

        // 1. No horizontal page scroll
        const overflow = await page.evaluate(() => ({
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
        }));
        expect(
          overflow.scrollWidth,
          `Horizontal overflow on ${route} at ${vp.width}px`
        ).toBeLessThanOrEqual(overflow.innerWidth);

        // 2. No visible text element below 12px computed font-size
        const tinyText = await page.evaluate(() => {
          const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
          const bad: { text: string; size: string; tag: string }[] = [];
          let node: Node | null;
          while ((node = walker.nextNode())) {
            if (!node.nodeValue || !node.nodeValue.trim()) continue;
            const el = node.parentElement;
            if (!el) continue;
            if (el.closest('svg, .katex, .monaco-editor')) continue;
            const style = window.getComputedStyle(el);
            if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
              continue;
            }
            const rect = el.getBoundingClientRect();
            if (rect.width === 0 || rect.height === 0) continue;
            const fontSize = parseFloat(style.fontSize);
            if (fontSize < 11.9) {
              bad.push({
                text: node.nodeValue.trim().slice(0, 30),
                size: style.fontSize,
                tag: el.tagName,
              });
            }
          }
          return bad;
        });
        expect(tinyText, `Found <12px text on ${route} at ${vp.width}px`).toEqual([]);

        // 3. At most 1 DB-unreachable banner
        const dbBannerCount = await page
          .locator('[role="status"]', { hasText: "Progress can't be saved" })
          .count();
        expect(dbBannerCount).toBeLessThanOrEqual(1);

        // 4. Stepper height <= 72px on chapter pages
        const stepper = page.locator('[data-testid="stage-stepper"]');
        if ((await stepper.count()) > 0) {
          const box = await stepper.boundingBox();
          expect(box).not.toBeNull();
          expect(box!.height).toBeLessThanOrEqual(72);
        }
      });
    }
  });
}
