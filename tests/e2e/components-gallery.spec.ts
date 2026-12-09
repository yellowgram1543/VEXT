import { test, expect } from '@playwright/test';

test.describe('Component Gallery (/debug/components)', () => {
  test('renders every gallery block with zero console or page errors', async ({ page }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });

    await page.goto('/debug/components', { waitUntil: 'networkidle' });

    await expect(
      page.getByRole('heading', { name: /Component Gallery \(Dev Reference\)/i })
    ).toBeVisible();

    const blocks = page.locator('[data-gallery-block]');
    const count = await blocks.count();
    expect(count).toBeGreaterThanOrEqual(25);

    // Ensure no dev-only "Unknown block type" error boxes rendered
    await expect(page.getByText(/Unknown block type/i)).toHaveCount(0);

    expect(pageErrors, `Page errors: ${pageErrors.join('\n')}`).toEqual([]);
    expect(consoleErrors, `Console errors: ${consoleErrors.join('\n')}`).toEqual([]);
  });
});
