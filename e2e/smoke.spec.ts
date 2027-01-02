import { expect, test } from '@playwright/test';

test('end-to-end workbench flow: Import -> Quality -> Spreadsheet -> Trends -> Cycles', async ({ page }) => {
  const pageErrors: string[] = [];
  const consoleErrors: string[] = [];
  page.on('pageerror', (err) => pageErrors.push(err.message));
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });

  await page.goto('/');

  // Import screen starts with Open Workspace disabled until stations are loaded.
  const openBtn = page.getByRole('button', { name: 'Open Workspace' });
  await expect(openBtn).toBeDisabled();

  // One click loads the Tri-State sample stations (boots Pyodide + parses via crg_climate)
  // and opens Climate Trends with all of them compared.
  await page.getByRole('button', { name: 'Load sample stations' }).click();
  await expect(page.getByRole('tab', { name: 'Climate Trends' })).toHaveAttribute('aria-selected', 'true', { timeout: 90_000 });
  await expect(page.getByRole('button', { name: /^Compare All/ })).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('#panel-trends .js-plotly-plot .main-svg').first()).toBeVisible();

  // Back on the import screen the stations are listed, and the samples cannot be added twice.
  await page.getByRole('button', { name: 'Import' }).click();
  await expect(page.getByText('Loaded stations (3)')).toBeVisible();
  for (const name of ['Philadelphia', 'LaGuardia', 'Newark']) {
    await expect(page.locator('.station-row', { hasText: name })).toContainText('daily · 1940–2026');
  }
  await expect(page.getByRole('button', { name: 'Load sample stations' })).toHaveCount(0);
  await openBtn.click();

  // The station list includes partial 2026, but the workspace starts with full calendar years.
  await expect(page.getByLabel('Start year', { exact: true })).toHaveValue('1940');
  await expect(page.getByLabel('End year', { exact: true })).toHaveValue('2025');

  // 1. Data & Quality tab renders station coverage & homogeneity plot.
  await page.locator('#scope-sidebar').getByRole('button', { name: 'Philadelphia' }).click();
  await page.getByRole('tab', { name: 'Data & Quality' }).click();
  await expect(page.getByRole('tab', { name: 'Data & Quality' })).toHaveAttribute('aria-selected', 'true');
  await expect(page.locator('#panel-quality .js-plotly-plot').first()).toBeVisible();

  // 2. Spreadsheet tab: edit a cell via the formula bar, then Undo and Redo.
  await page.getByRole('tab', { name: 'Spreadsheet' }).click();
  await expect(page.getByRole('grid')).toBeVisible();

  const tmaxCell = page.locator('#cell-0-1');
  await expect(tmaxCell).toBeVisible();
  const originalVal = (await tmaxCell.textContent())?.trim() ?? '';
  await tmaxCell.click();

  const formulaInput = page.getByLabel('Active cell value');
  await formulaInput.click();
  await formulaInput.fill('99.5');
  await formulaInput.press('Enter');
  await expect(tmaxCell).toHaveText('99.5');

  await page.getByRole('button', { name: 'Undo' }).click();
  await expect(tmaxCell).toHaveText(originalVal);

  await page.getByRole('button', { name: 'Redo' }).click();
  await expect(tmaxCell).toHaveText('99.5');

  // Revert back so downstream trend/cycle calculations match the clean baseline.
  await page.getByRole('button', { name: 'Undo' }).click();

  // 3. Climate Trends tab renders the Plotly chart.
  await page.getByRole('tab', { name: 'Climate Trends' }).click();
  await expect(page.locator('#panel-trends .js-plotly-plot').first()).toBeVisible();

  // 4. Cycles tab renders MESA and Morlet Wavelet plots.
  await page.getByRole('tab', { name: 'Cycles' }).click();
  await expect(page.locator('#panel-cycles .js-plotly-plot').first()).toBeVisible();

  expect(pageErrors).toEqual([]);
  expect(consoleErrors).toEqual([]);
});
