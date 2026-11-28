const { test, expect } = require('@playwright/test');

test('Generate cards drop to icons when a title no longer fits, and come back', async ({ page }) => {
  await page.goto('/index.html');
  await page.evaluate(() => {
    const host = document.createElement('div');
    host.id = 'studio-root';
    host.style.cssText = 'position:fixed;left:0;top:0;width:380px;height:600px;z-index:9999;display:flex;flex-direction:column;background:#fff';
    document.body.appendChild(host);
    ReactDOM.createRoot(host).render(React.createElement(window.StudioListView, {
      includedCount: 1, savedItems: [], reviewItems: [], llmConfigured: true, onGenerate() {},
    }));
  });
  const root = page.locator('#studio-root');
  const card = root.getByRole('button', { name: 'Generate A mind map from 1 selected source' });
  const setWidth = (px) => page.evaluate((w) => { document.getElementById('studio-root').style.width = w + 'px'; }, px);

  await expect(card).toContainText('A mind map');
  await expect(root.locator('[data-compact]')).toHaveCount(0);

  await setWidth(240);
  await expect(root.locator('[data-compact]')).toHaveCount(1);
  await expect(card).not.toContainText('A mind map');
  // the name is still reachable: hover shows it
  await card.hover();
  await expect(root.getByRole('tooltip')).toContainText('A mind map');

  await setWidth(380);
  await expect(root.locator('[data-compact]')).toHaveCount(0);
  await expect(card).toContainText('A mind map');
});
