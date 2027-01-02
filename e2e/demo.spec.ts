import { expect, test } from '@playwright/test';

test('?demo=1 opens the samples compared on a phone, and a reload adds no duplicates', async ({ page }) => {
  const pageErrors: string[] = [];
  page.on('pageerror', (err) => pageErrors.push(err.message));
  const downloads: string[] = [];
  page.on('request', (req) => {
    if (req.url().includes('/samples/')) downloads.push(req.url());
  });
  await page.setViewportSize({ width: 430, height: 932 });
  await page.goto('/?demo=1');
  await expect(page.getByText('Loading sample stations…')).toBeVisible();

  const expectComparison = async () => {
    await expect(page.getByRole('tab', { name: 'Climate Trends' })).toHaveAttribute('aria-selected', 'true', { timeout: 90_000 });
    await expect(page.locator('#panel-trends .js-plotly-plot .legend')).toBeVisible();
    for (const name of ['Philadelphia', 'LaGuardia', 'Newark']) {
      await expect(page.locator('#panel-trends .js-plotly-plot .legend')).toContainText(name);
    }
  };
  await expectComparison();
  expect(downloads).toHaveLength(3);

  // The landing view fits both phone widths with no tab cut off.
  for (const width of [430, 390]) {
    await page.setViewportSize({ width, height: 932 });
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await expect(page.getByRole('tablist', { name: 'Workspace sections' })).not.toHaveAttribute('data-clipped');
  }

  await page.waitForTimeout(1800); // autosave is debounced
  await page.reload();
  await expectComparison();
  expect(downloads).toHaveLength(3);
  await page.getByRole('button', { name: 'Import' }).click();
  await expect(page.getByText('Loaded stations (3)')).toBeVisible();
  expect(pageErrors).toEqual([]);
});
