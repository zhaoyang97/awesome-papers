const assert = require('node:assert/strict');
const { chromium, devices } = require('playwright-core');

async function main() {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE });
  try {
    for (const [prefix, label] of [['', '搜索论文'], ['en/', 'Search papers']]) {
      const page = await browser.newPage(devices['Pixel 7']);
      page.setDefaultTimeout(8000);
      // External scripts (such as MathJax) are unrelated to local search.
      const origin = new URL(process.argv[2]).origin;
      await page.route('**/*', route => new URL(route.request().url()).origin === origin ? route.continue() : route.abort());
      const base = new URL(prefix, process.argv[2]).href;
      const catalogRequests = [];
      page.on('request', request => {
        if (/quick-search\.json|search_index\.json/.test(request.url())) catalogRequests.push(request.url());
      });
      await page.goto(base);
      assert.deepEqual(catalogRequests, []);
      assert.equal(await page.locator('section[aria-labelledby="reading-paths"]').count(), 1);
      await page.getByRole('button', { name: label }).click();
      const input = page.getByRole('searchbox');
      const first = page.locator('#quick-search-results a').first();
      await input.fill('Transformer');
      const expected = base + 'era3_attention/2017_transformer/';
      assert.equal(await first.getAttribute('href'), expected);
      assert.deepEqual(catalogRequests, [base + 'assets/quick-search.json']);
      await input.press('Escape');
      await input.waitFor({ state: 'hidden' });
      await page.getByRole('button', { name: label }).click();
      await input.press('Enter');
      await page.waitForURL(expected);
      await page.close();
      console.log(label + ': lazy loading, result order, Esc, and Enter passed');
    }
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
