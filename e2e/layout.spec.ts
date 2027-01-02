import { readFileSync } from 'node:fs';
import { expect, test, type Page } from '@playwright/test';

async function openSamples(page: Page) {
  await page.goto('/');
  await page.getByRole('button', { name: 'Load sample stations' }).click();
  await expect(page.getByRole('tab', { name: 'Climate Trends' })).toHaveAttribute('aria-selected', 'true', { timeout: 90_000 });
}

/** Leave Compare All for one station, on a screen wide enough for the sidebar. */
const pickStation = (page: Page, name: string) => page.locator('#scope-sidebar').getByRole('button', { name }).click();

const sidebarWidth = (page: Page) => page.locator('#scope-sidebar').evaluate((el) => Math.round(el.getBoundingClientRect().width));

test('desktop: chart above the fold, resizable station panel, charts and grid follow without remounting', async ({ page }, info) => {
  const pageErrors: string[] = [];
  page.on('pageerror', (err) => pageErrors.push(err.message));
  await page.setViewportSize({ width: 1280, height: 800 });
  await openSamples(page);
  await pickStation(page, 'Philadelphia');

  // Trends at 1280×800: the chart starts high on the page and the readings sit below it.
  await page.getByRole('tab', { name: 'Climate Trends' }).click();
  const plot = page.locator('#panel-trends .js-plotly-plot').first();
  await expect(plot.locator('.main-svg').first()).toBeVisible();
  await expect(page.getByLabel('Trend statistics')).toBeVisible();
  const chartTop = (await plot.boundingBox())!.y;
  expect(chartTop).toBeLessThanOrEqual(300);
  info.annotations.push({ type: 'chart top at 1280×800', description: `${Math.round(chartTop)}px` });
  expect((await page.getByLabel('Trend statistics').boundingBox())!.y).toBeGreaterThan(chartTop);
  expect(await sidebarWidth(page)).toBe(232);
  // Default Annual trace renders at 50% opacity so the linear trend and 9-yr Gaussian stand out.
  expect(await plot.locator('g.trace.scatter').first().evaluate((el) => Number(getComputedStyle(el).opacity))).toBeCloseTo(0.5, 2);
  await page.screenshot({ path: info.outputPath('trends-1280.png') });

  // Inline Chart style tray opens and closes cleanly without horizontal overflow at 1280×800.
  const styleBtn = page.locator('#panel-trends').getByRole('button', { name: /^Chart style/ });
  await expect(styleBtn).toHaveAttribute('aria-expanded', 'false');
  await styleBtn.click();
  await expect(styleBtn).toHaveAttribute('aria-expanded', 'true');
  await expect(page.locator('#panel-trends .style-tray')).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(1280);
  await page.keyboard.press('Escape');
  await expect(styleBtn).toHaveAttribute('aria-expanded', 'false');

  // Fonts are the self-hosted Plex faces, and numbers use Mono.
  const loaded = await page.evaluate(async () => {
    await document.fonts.ready;
    return [...document.fonts].filter((f) => f.status === 'loaded').map((f) => `${f.family.replace(/"/g, '')} ${f.weight}`);
  });
  expect(loaded).toEqual(expect.arrayContaining(['IBM Plex Sans 400', 'IBM Plex Sans 600', 'IBM Plex Mono 400']));
  expect(await page.evaluate(() => document.fonts.check('13px "IBM Plex Mono"', '1950 −0.42'))).toBe(true);
  expect(await page.locator('.stat-ledger dd').first().evaluate((el) => getComputedStyle(el).fontFamily)).toMatch(/^"IBM Plex Mono"/);
  expect(await plot.locator('.xtick text').first().evaluate((el) => getComputedStyle(el).fontFamily)).toMatch(/IBM Plex Mono/);

  // Drag the rule: the chart reflows in place, without a window resize or a new chart element.
  await plot.evaluate((el) => el.setAttribute('data-probe', 'kept'));
  const svgWidth = () => plot.locator('.main-svg').first().evaluate((el) => Math.round(el.getBoundingClientRect().width));
  const before = await svgWidth();
  const sep = page.getByRole('separator', { name: 'Resize station panel' });
  const box = (await sep.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, 400);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 40, 400, { steps: 4 });
  await page.mouse.move(box.x + box.width / 2 + 80, 400, { steps: 4 });
  await page.mouse.up();
  expect(await sidebarWidth(page)).toBe(312);
  await expect.poll(svgWidth).toBeLessThanOrEqual(before - 70);
  await expect(page.locator('#panel-trends .js-plotly-plot[data-probe="kept"]')).toHaveCount(1);

  // Past the bounds it stops at 340 and 188.
  const box2 = (await sep.boundingBox())!;
  await page.mouse.move(box2.x + 5, 400);
  await page.mouse.down();
  await page.mouse.move(box2.x + 400, 400, { steps: 5 });
  await page.mouse.up();
  expect(await sidebarWidth(page)).toBe(340);
  await sep.focus();
  await page.keyboard.press('Home');
  expect(await sidebarWidth(page)).toBe(188);
  await expect(sep).toHaveAttribute('aria-valuenow', '188');
  await expect.poll(svgWidth).toBeGreaterThan(before);

  // Collapse: the canvas widens, the chart follows, and the choice survives a reload.
  await page.getByRole('button', { name: 'Station panel' }).click();
  expect(await sidebarWidth(page)).toBe(44);
  await expect(page.getByRole('separator', { name: 'Resize station panel' })).toHaveCount(0);
  const collapsed = await svgWidth();
  await expect.poll(svgWidth).toBeGreaterThan(before + 150);
  await expect(page.locator('#panel-trends .js-plotly-plot[data-probe="kept"]')).toHaveCount(1);
  await page.screenshot({ path: info.outputPath('trends-1280-collapsed.png') });
  await page.waitForTimeout(1500); // the session autosave is debounced
  await page.reload();
  await page.getByRole('button', { name: 'Open Workspace' }).click();
  expect(await sidebarWidth(page)).toBe(44);
  await page.getByRole('button', { name: 'Station panel' }).click();
  expect(await sidebarWidth(page)).toBe(188);
  expect(collapsed).toBeGreaterThan(0);

  // Spreadsheet: resizing keeps the scroll position and selection, closes a column menu, and editing still works.
  await page.getByRole('tab', { name: 'Spreadsheet' }).click();
  const grid = page.getByRole('grid');
  await expect(grid).toBeVisible();
  await grid.evaluate((el) => {
    el.scrollTop = 26 * 40;
  });
  await page.locator('.col-head').nth(1).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  const active = await grid.getAttribute('aria-activedescendant');
  const scrolled = await grid.evaluate((el) => el.scrollTop);
  expect(scrolled).toBeGreaterThan(0);
  await page.getByRole('separator', { name: 'Resize station panel' }).focus();
  await page.keyboard.press('ArrowRight');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  expect(await sidebarWidth(page)).toBe(204);
  expect(await grid.evaluate((el) => el.scrollTop)).toBe(scrolled);
  expect(await grid.getAttribute('aria-activedescendant')).toBe(active);
  await grid.evaluate((el) => {
    el.scrollTop = 0;
  });
  await page.locator('#cell-0-1').click();
  const bar = page.getByLabel('Active cell value');
  const original = await bar.inputValue();
  await bar.fill('99.5');
  await bar.press('Enter');
  await expect(page.locator('#cell-0-1')).toHaveText('99.5');
  await page.getByRole('button', { name: 'Undo' }).click();
  await expect(page.locator('#cell-0-1')).toHaveText(original);
  await page.screenshot({ path: info.outputPath('sheet-1280.png') });

  // Compare All returns after the single-station spreadsheet.
  await page.getByRole('tab', { name: 'Climate Trends' }).click();
  await page.getByRole('button', { name: /^Compare All/ }).click();
  await page.getByRole('tab', { name: 'Spreadsheet' }).click();
  await expect(page.getByRole('button', { name: /^Compare All/ })).toBeDisabled();
  await page.getByRole('tab', { name: 'Climate Trends' }).click();
  await expect(page.getByRole('button', { name: /^Compare All/ })).toHaveAttribute('aria-pressed', 'true');

  expect(pageErrors).toEqual([]);
});

test('PNG export draws the chart in IBM Plex', async ({ page }, info) => {
  // Keep each chart SVG the export draws to its canvas, to check what it embeds.
  await page.addInitScript(() => {
    const drawn: string[] = [];
    Object.assign(window, { chartSvgs: drawn });
    const decode = HTMLImageElement.prototype.decode;
    HTMLImageElement.prototype.decode = function () {
      if (this.src.startsWith('data:image/svg+xml')) drawn.push(this.src);
      return decode.call(this);
    };
  });
  await page.setViewportSize({ width: 1280, height: 800 });
  await openSamples(page);
  await pickStation(page, 'Philadelphia');
  await expect(page.locator('#panel-trends .js-plotly-plot .main-svg').first()).toBeVisible();
  await page.evaluate(() => document.fonts.ready);

  const exportPng = async (name: string) => {
    const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Download PNG' }).click()]);
    const file = info.outputPath(name);
    await download.saveAs(file);
    return readFileSync(file);
  };

  // With the font files unreachable the export still works, in system fonts (Plotly's own path).
  await page.route('**/*.woff2', (route) => route.abort());
  const system = await exportPng('trend-export-system-fonts.png');
  await page.unroute('**/*.woff2');
  const plex = await exportPng('trend-export.png');

  for (const png of [system, plex]) expect(png.subarray(1, 4).toString()).toBe('PNG');
  // Width and height from the IHDR chunk: twice the clamped chart size, the same for both.
  const size = (png: Buffer) => [png.readUInt32BE(16), png.readUInt32BE(20)];
  const [width, height] = size(plex);
  expect(size(system)).toEqual([width, height]);
  expect(width / 2).toBeGreaterThanOrEqual(720);
  expect(width / 2).toBeLessThanOrEqual(1400);
  expect(height / 2).toBeGreaterThan(300);
  // A chart image cannot reach the page's web fonts, so only the embedded faces can change its text.
  expect(plex.equals(system)).toBe(false);

  // The SVG behind the Plex PNG carries all three faces as WOFF2 files ("wOF2" is "d09GMg" in base64).
  const svgs = await page.evaluate(() => (window as unknown as { chartSvgs: string[] }).chartSvgs);
  expect(svgs).toHaveLength(1);
  const svg = decodeURIComponent(svgs[0].slice(svgs[0].indexOf(',') + 1));
  for (const face of ['"IBM Plex Sans";font-style:normal;font-weight:400', '"IBM Plex Sans";font-style:normal;font-weight:600', '"IBM Plex Mono";font-style:normal;font-weight:400']) {
    expect(svg).toContain(`@font-face{font-family:${face};src:url(data:font/woff2;base64,d09GMg`);
  }
  // Drawn again the same way, that SVG gives the downloaded pixels; without its faces it does not.
  const diff = await page.evaluate(
    async ({ png, src, width, height }) => {
      const pixels = async (url: string) => {
        const img = new Image();
        img.src = url;
        await img.decode();
        const canvas = Object.assign(document.createElement('canvas'), { width, height });
        const ctx = canvas.getContext('2d')!;
        ctx.drawImage(img, 0, 0, width, height);
        return ctx.getImageData(0, 0, width, height).data;
      };
      const changed = (a: Uint8ClampedArray, b: Uint8ClampedArray) => {
        let n = 0;
        for (let i = 0; i < a.length; i += 4) if (Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]) > 24) n++;
        return n;
      };
      const exported = await pixels(`data:image/png;base64,${png}`);
      const unfonted = decodeURIComponent(src.slice(src.indexOf(',') + 1)).replace(/<defs><style type="text\/css">@font-face[^<]*<\/style><\/defs>/, '');
      return {
        redrawn: changed(exported, await pixels(src)),
        withoutFaces: changed(exported, await pixels(`data:image/svg+xml;charset=utf-8,${encodeURIComponent(unfonted)}`)),
      };
    },
    { png: plex.toString('base64'), src: svgs[0], width, height },
  );
  expect(diff.redrawn).toBe(0);
  expect(diff.withoutFaces).toBeGreaterThan(500);
  await info.attach('export', { path: info.outputPath('trend-export.png'), contentType: 'image/png' });
});

/** The tab's box against the visible part of the tab strip. */
const tabInStrip = (page: Page, name: string) =>
  page.getByRole('tab', { name }).evaluate((el) => {
    const tab = el.getBoundingClientRect();
    const strip = el.parentElement!.getBoundingClientRect();
    return { inside: tab.left >= strip.left - 0.5 && tab.right <= strip.right + 0.5, clipped: el.parentElement!.dataset.clipped ?? 'none' };
  });

test('tabs: the chosen tab stays in view when the window narrows to a phone', async ({ page }, info) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await openSamples(page);
  await pickStation(page, 'Philadelphia');
  await page.getByRole('tab', { name: 'Cycles' }).click();
  await expect(page.getByRole('tab', { name: 'Cycles' })).toHaveAttribute('aria-selected', 'true');
  await expect(page.locator('#panel-cycles .js-plotly-plot .main-svg').first()).toBeVisible();
  const mesaHead = page.locator('#panel-cycles .sec-head').first();
  const headBefore = (await mesaHead.boundingBox())!.height;
  await mesaHead.locator('summary').click();
  await expect(mesaHead.getByLabel('AR order')).toBeVisible();
  expect((await mesaHead.boundingBox())!.height).toBeLessThanOrEqual(headBefore + 12);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(1280);
  // Everything fits on a desktop, so neither edge fades.
  expect(await tabInStrip(page, 'Cycles')).toEqual({ inside: true, clipped: 'none' });

  // All four tabs fit on common phones, each a full-height touch target.
  for (const width of [430, 390]) {
    await page.setViewportSize({ width, height: 844 });
    for (const name of ['Data & Quality', 'Spreadsheet', 'Climate Trends', 'Cycles']) {
      await expect.poll(() => tabInStrip(page, name)).toEqual({ inside: true, clipped: 'none' });
      expect((await page.getByRole('tab', { name }).boundingBox())!.height).toBe(44);
    }
    const importBox = (await page.getByRole('button', { name: 'Import' }).boundingBox())!;
    expect(importBox.height).toBe(44);
    expect(importBox.x + importBox.width).toBeLessThanOrEqual(width);
    // The chart follows the window a moment later.
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  }

  // The narrowest phones still scroll the strip.
  await page.setViewportSize({ width: 320, height: 844 });
  await expect.poll(() => tabInStrip(page, 'Cycles')).toEqual({ inside: true, clipped: 'start' });
  await page.locator('.ws-topbar').screenshot({ path: info.outputPath('mobile-tabs-cycles.png') });

  // Back at the first tab only the far edge, which hides tabs, fades.
  await page.getByRole('tab', { name: 'Data & Quality' }).click();
  await expect.poll(() => tabInStrip(page, 'Data & Quality')).toEqual({ inside: true, clipped: 'end' });
  await page.locator('.ws-topbar').screenshot({ path: info.outputPath('mobile-tabs-quality.png') });
});

test('mobile: one scope line, every tab and no sideways overflow', async ({ page }, info) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await openSamples(page);
  const strip = page.locator('details.scope-strip-m');
  await expect(strip).toBeVisible();
  await expect(strip).not.toHaveAttribute('open', '');
  await expect(page.getByRole('separator', { name: 'Resize station panel' })).toHaveCount(0);
  await expect(page.locator('#scope-sidebar')).toHaveCount(0);
  await strip.locator('summary').click();
  await strip.getByRole('button', { name: 'Philadelphia' }).click();
  await strip.locator('summary').click();
  await expect(strip).not.toHaveAttribute('open', '');
  const topbar = (await page.locator('.ws-topbar').boundingBox())!;
  expect(topbar.height).toBe(44);
  const importBox = (await page.getByRole('button', { name: 'Import' }).boundingBox())!;
  expect(importBox.x + importBox.width).toBeLessThanOrEqual(390);

  for (const tab of ['Data & Quality', 'Climate Trends', 'Cycles', 'Spreadsheet']) {
    await page.getByRole('tab', { name: tab }).click();
    if (tab !== 'Spreadsheet') await expect(page.locator('.js-plotly-plot .main-svg').first()).toBeVisible();
    else await expect(page.getByRole('grid')).toBeVisible();
    await page.waitForTimeout(300);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
    await page.screenshot({ path: info.outputPath(`mobile-${tab.replace(/\W+/g, '-').toLowerCase()}.png`), fullPage: true });
  }

  await page.getByRole('tab', { name: 'Climate Trends' }).click();
  const mobileStyleBtn = page.locator('#panel-trends').getByRole('button', { name: /^Chart style/ });
  await mobileStyleBtn.click();
  await expect(mobileStyleBtn).toHaveAttribute('aria-expanded', 'true');
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await mobileStyleBtn.click();
  await expect(mobileStyleBtn).toHaveAttribute('aria-expanded', 'false');

  await strip.locator('summary').click();
  await expect(strip).toHaveAttribute('open', '');
  await expect(page.getByRole('spinbutton', { name: 'Start year' })).toBeVisible();
  await page.screenshot({ path: info.outputPath('mobile-scope-open.png') });
  // The canvas follows below the opened strip in normal flow.
  const stripBottom = (await strip.boundingBox())!;
  const canvasTop = (await page.locator('main.ws-canvas').boundingBox())!.y;
  expect(canvasTop).toBeGreaterThanOrEqual(stripBottom.y + stripBottom.height - 1);
});
