import { test, expect } from '@playwright/test';

const APPLY_REFERENCE_SOLUTION = `import numpy as np

def add_all(vectors):
    if len({len(v) for v in vectors}) > 1:
        raise ValueError("all vectors must have the same length")
    total = np.zeros(len(vectors[0]))
    for v in vectors:
        total = total + v
    return total
`;

test.describe('Test Lab Pipeline E2E (Section 4)', () => {
  test('walks through all 5 stages, verifies security gates, answer hiding, retake, and persistence', async ({
    page,
    request,
  }) => {
    // Start fresh
    const resetRes = await request.delete('/api/progress/test-pipeline');
    expect(resetRes.ok()).toBe(true);

    // 1. Open the chapter & check answer hiding in SSR HTML
    const htmlRes = await request.get('/chapters/00-pipeline-test');
    expect(htmlRes.ok()).toBe(true);
    const html = await htmlRes.text();
    expect(html).not.toContain('"correctAnswer"');
    expect(html).toContain('rubric');

    await page.goto('/chapters/00-pipeline-test');
    await expect(page.getByText('TEST CHAPTER. This text block checks')).toBeVisible();

    // 2. Security skip test (403 on PRACTICE and TEST with spoofed score)
    const skipPracticeStatus = await page.evaluate(async () => {
      const r = await fetch('/api/progress/test-pipeline/unlock', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ currentStage: 'PRACTICE' }),
      });
      return r.status;
    });
    expect(skipPracticeStatus).toBe(403);

    const skipTestStatus = await page.evaluate(async () => {
      const r = await fetch('/api/progress/test-pipeline/unlock', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ currentStage: 'TEST', answers: {}, score: 1 }),
      });
      return r.status;
    });
    expect(skipTestStatus).toBe(403);

    // 3. Understand -> Reinforce
    await page.locator('input[type="checkbox"]').first().check();
    await page.getByRole('button', { name: /Continue to Reinforce/i }).click();
    await expect(page.getByRole('heading', { name: /Reinforcement Lab/i })).toBeVisible();

    // 4. Reinforce -> Practice
    await page.getByRole('button', { name: /Continue to Practice/i }).click();
    await expect(page.getByRole('button', { name: /Complete Practice/i })).toBeDisabled();

    // 5. Practice: Math (5 wrong, 4 right)
    await page.getByRole('button', { name: /^math$/i }).click();
    const mathInput = page.getByLabel('Math answer for t-math-1');
    await mathInput.fill('5');
    await page.getByRole('button', { name: /Check Answer/i }).click();
    await expect(page.getByText('Incorrect')).toBeVisible();

    await mathInput.fill('4');
    await page.getByRole('button', { name: /Check Answer/i }).click();
    await expect(page.getByText('Correct')).toBeVisible();

    // 5b. Practice: Concept (option 2)
    await page.getByRole('button', { name: /^concept$/i }).click();
    await page.getByRole('button', { name: '(1, 2) and (3, 4)' }).click();
    await page.getByRole('button', { name: /Check Answer/i }).click();
    await expect(page.getByText('Correct')).toBeVisible();

    // 5c. Practice: Coding (run starter -> fail, then fix -> pass in Pyodide)
    await page.getByRole('button', { name: /^coding$/i }).click();
    await page.getByRole('button', { name: /Run Code/i }).click();
    await expect(page.getByText('Tests failed')).toBeVisible({ timeout: 60_000 });

    // Update Monaco editor value cleanly via editor API / keyboard
    await page.evaluate(() => {
      const w = window as unknown as {
        monaco?: {
          editor: {
            getModels: () => Array<{ setValue: (v: string) => void }>;
          };
        };
      };
      const models = w.monaco?.editor.getModels() ?? [];
      if (models[0]) {
        models[0].setValue(
          'import numpy as np\n\ndef add(a, b):\n    return a + b\n\nprint(add(np.array([1, 2]), np.array([3, 4])))'
        );
      }
    });
    await page.getByRole('button', { name: /Run Code/i }).click();
    await expect(page.getByText('All tests passed')).toBeVisible({ timeout: 60_000 });

    // Complete Practice -> Quiz
    const completePracticeBtn = page.getByRole('button', { name: /Complete Practice/i });
    await expect(completePracticeBtn).toBeEnabled();
    await completePracticeBtn.click();
    await page.getByRole('button', { name: /Go to Quiz/i }).click();

    // Helper to walk all 5 quiz questions
    async function takeQuiz(opts: { q1Wrong: boolean; q5TickAll: boolean }) {
      // Q1 (MCQ): option 1 wrong "(3, 8)", option 2 right "(4, 6)"
      await page.getByRole('button', { name: opts.q1Wrong ? '(3, 8)' : '(4, 6)' }).click();
      await page.getByRole('button', { name: /Submit Verdict/i }).click();
      await page.getByRole('button', { name: /Next Challenge/i }).click();

      // Q2 (True/False): True
      await page.getByRole('button', { name: /^True$/ }).click();
      await page.getByRole('button', { name: /Submit Verdict/i }).click();
      await page.getByRole('button', { name: /Next Challenge/i }).click();

      // Q3 (Numerical): 5
      await page.getByTitle('Numerical Answer Input').fill('5');
      await page.getByRole('button', { name: /Submit Verdict/i }).click();
      await page.getByRole('button', { name: /Next Challenge/i }).click();

      // Q4 (Debugging): option 3
      await page.getByRole('button', { name: /The arrays have different lengths/i }).click();
      await page.getByRole('button', { name: /Submit Verdict/i }).click();
      await page.getByRole('button', { name: /Next Challenge/i }).click();

      // Q5 (Interview): >= 20 chars, then tick 1 or all 3 points
      await page
        .locator('#essay-answer')
        .fill('Vectors must have matching lengths so we add components one by one, e.g. (1,2)+(3,4)=(4,6).');
      await page.getByRole('button', { name: /Finalize Answer/i }).click();
      const boxes = page.locator('input[type="checkbox"]');
      await boxes.nth(0).check();
      if (opts.q5TickAll) {
        await boxes.nth(1).check();
        await boxes.nth(2).check();
      }
      await page.getByRole('button', { name: /Submit Verdict/i }).click();
      await page.getByRole('button', { name: /Complete Assessment/i }).click();
    }

    // 6. Quiz, failing (60%)
    await takeQuiz({ q1Wrong: true, q5TickAll: false });
    await expect(page.getByText('Mastery Failed')).toBeVisible();
    await expect(page.getByText(/Score: 60%/i)).toBeVisible();

    // 7. Quiz, retake and pass with exactly 80%
    await page.getByRole('button', { name: /Try Again/i }).click();
    await takeQuiz({ q1Wrong: true, q5TickAll: true });
    await expect(page.getByText('Mastery Achieved!')).toBeVisible();
    await expect(page.getByText(/Score: 80%/i)).toBeVisible();
    await expect(page.getByText(/Attempts: 2 \| Best: 80%/i)).toBeVisible();

    await page.getByRole('button', { name: /Proceed to Apply/i }).click();

    // 8. Apply stage
    await page
      .locator('#apply-strategy')
      .fill('Check vector shapes up front and sum all NumPy arrays elementwise.');
    await page.getByRole('button', { name: /Start Implementation/i }).click();

    await page.locator('#pipeline-code').fill(APPLY_REFERENCE_SOLUTION);
    await page.getByRole('button', { name: /Run Code/i }).click();
    await expect(page.getByText(/Python Output/i)).toBeVisible({ timeout: 60_000 });

    await page.getByRole('button', { name: /Proceed to Gauntlet/i }).click();
    await page.getByRole('button', { name: /Run Gauntlet Tests/i }).click();
    await expect(page.getByText(/ROBUSTNESS: 3 \/ 3 \(100%\)/i)).toBeVisible({ timeout: 60_000 });

    await page.getByRole('button', { name: /Continue to Postmortem/i }).click();
    await page
      .locator('#apply-reflection')
      .fill(
        'I validated mismatched vector lengths with a set comprehension and verified every milestone assertion in Pyodide.'
      );
    await page.getByRole('button', { name: /Seal Solution & Complete Chapter/i }).click();

    // 9. Persistence after reload
    await page.waitForTimeout(500);
    await page.reload();
    const progRes = await request.get('/api/progress/test-pipeline');
    const prog = await progRes.json();
    expect(prog.completed).toBe(true);
    expect(prog.highestStage).toBe('APPLY');
  });
});
