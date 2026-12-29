import { expect, test, type Page } from '@playwright/test';

/** Three stations in the layout of NOAA GHCNm v4 homogenized monthly temperatures. */
function ghcnmCsv(): string {
  const lines = ['station,id,year,month,temp_f_adj,temp_f_raw,adj_f'];
  ['Alpha', 'Beta', 'Gamma'].forEach((name, k) => {
    for (let y = 1950; y <= 2020; y++) {
      for (let m = 1; m <= 12; m++) {
        const adjusted = 52 + k + 20 * Math.sin((m - 4) / 1.91) + 0.04 * (y - 1950) + Math.sin(0.9 * y + k / 9);
        const raw = adjusted - (k === 0 && y < 1985 ? 2 : 0);
        lines.push([name, `USW0000000${k}`, y, m, adjusted.toFixed(3), raw.toFixed(3), (adjusted - raw).toFixed(3)].join(','));
      }
    }
  });
  return lines.join('\n');
}

/** Text drawn sideways in any chart on the page. */
function sidewaysText(page: Page): Promise<string[]> {
  return page.locator('.js-plotly-plot svg text').evaluateAll((nodes) =>
    nodes.filter((n) => {
      const m = (n as SVGTextElement).getScreenCTM();
      return !!n.textContent && !!m && Math.abs(m.b) > 0.5;
    }).map((n) => n.textContent ?? ''));
}

test('homogenized monthly file: import, every tab, responsive charts and restore', async ({ page }) => {
  const pageErrors: string[] = [];
  page.on('pageerror', (err) => pageErrors.push(err.message));
  await page.goto('/');
  await page.locator('input[type=file]').setInputFiles({ name: 'ghcnm.csv', mimeType: 'text/csv', buffer: Buffer.from(ghcnmCsv()) });
  const open = page.getByRole('button', { name: 'Open Workspace' });
  await expect(open).toBeEnabled({ timeout: 90_000 });
  await expect(page.getByText('Loaded stations (3)')).toBeVisible();
  await open.click();

  // Quality: coverage in months, and the break that only the raw column has.
  const chart = page.locator('.js-plotly-plot').first();
  await expect(chart.locator('.main-svg').first()).toBeVisible();
  await expect(page.getByText(/at least 10 of its 12 months/)).toBeVisible();
  await page.getByLabel('Column').selectOption('temp_f_raw');
  await expect(page.getByText(/Possible abrupt shift beginning 1985/)).toBeVisible();
  expect(await sidewaysText(page)).toEqual([]);

  // Trends: the chart follows the window in both directions.
  await page.getByRole('tab', { name: 'Climate Trends' }).click();
  await page.getByLabel('Season').selectOption('DJF');
  await expect(page.getByText('DJF mean temp_f_raw (°F)')).toBeVisible();
  const drawnHeight = () => chart.locator('.main-svg').first().evaluate((el) => el.getBoundingClientRect().height);
  await expect.poll(drawnHeight).toBeCloseTo(0.46 * 800, 0);
  await page.setViewportSize({ width: 1800, height: 1100 });
  await expect.poll(drawnHeight).toBeCloseTo(0.46 * 1100, 0);
  expect((await page.locator('.ws-analysis').boundingBox())!.width).toBe(1400);
  await page.setViewportSize({ width: 1280, height: 800 });
  await expect.poll(drawnHeight).toBeCloseTo(0.46 * 800, 0);
  expect(await sidewaysText(page)).toEqual([]);

  // Cycles: spectrum and scalogram, then all stations.
  await page.getByRole('tab', { name: 'Cycles' }).click();
  await expect(page.locator('.js-plotly-plot')).toHaveCount(2);
  await expect(page.locator('.js-plotly-plot .colorbar, .js-plotly-plot .infolayer .cbtitle').first()).toBeAttached();
  expect(await sidewaysText(page)).toEqual([]);
  await page.getByRole('button', { name: 'Compare All' }).click();
  await expect(page.locator('.js-plotly-plot .legend')).toBeVisible();

  // A reload restores the YYYY-MM dates and the chosen column.
  await page.waitForTimeout(1800); // autosave is debounced
  await page.reload();
  await page.getByRole('button', { name: 'Open Workspace' }).click();
  await page.getByRole('tab', { name: 'Spreadsheet' }).click();
  await expect(page.getByRole('grid').getByText('1950-01', { exact: true })).toBeVisible();
  await page.getByRole('tab', { name: 'Climate Trends' }).click();
  await expect(page.getByText('DJF mean temp_f_raw').first()).toBeVisible({ timeout: 90_000 });
  expect(pageErrors).toEqual([]);
});
