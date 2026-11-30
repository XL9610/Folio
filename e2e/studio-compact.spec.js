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
  const card = root.getByRole('button', { name: 'Generate Mind map from 1 selected source' });
  const setWidth = (px) => page.evaluate((w) => { document.getElementById('studio-root').style.width = w + 'px'; }, px);

  await expect(card).toContainText('Mind map');
  await expect(root.locator('[data-compact]')).toHaveCount(0);

  await setWidth(240);
  await expect(root.locator('[data-compact]')).toHaveCount(1);
  await expect(card).not.toContainText('Mind map');
  // the name is still reachable: hover shows it
  await card.hover();
  await expect(root.getByRole('tooltip')).toContainText('Mind map');

  await setWidth(380);
  await expect(root.locator('[data-compact]')).toHaveCount(0);
  await expect(card).toContainText('Mind map');
});

test('mind map draws a connector to every visible child and expands all', async ({ page }) => {
  await page.goto('/index.html');
  await page.evaluate(() => {
    const leaf = (label) => ({ label, children: [] });
    const tree = { label: 'Root', children: [
      { label: 'Same', children: [leaf('a1'), leaf('a2')] },
      { label: 'Same', children: [leaf('b1')] }, // repeated label: branches are told apart by position
      leaf('Leaf'),
    ] };
    const host = document.createElement('div');
    host.id = 'mm-root';
    host.style.cssText = 'position:fixed;left:0;top:0;width:900px;height:700px;z-index:9999;background:#fff';
    document.body.appendChild(host);
    ReactDOM.createRoot(host).render(React.createElement(window.MindmapViewer, { tree, title: 'Root' }));
  });
  const root = page.locator('#mm-root');
  await expect(root.locator('path.mm-edge')).toHaveCount(3);
  await root.getByRole('button', { name: 'Expand branch' }).first().click();
  await expect(root.locator('path.mm-edge')).toHaveCount(5);
  await expect(root.getByText('b1')).toHaveCount(0);
  await root.getByRole('button', { name: 'Expand all' }).click();
  await expect(root.locator('path.mm-edge')).toHaveCount(6);
  await root.getByRole('button', { name: 'Collapse all' }).click();
  await expect(root.locator('path.mm-edge')).toHaveCount(3);
});

test('Studio lists generated artifacts and notes in separate sections', async ({ page }) => {
  await page.goto('/index.html');
  await page.evaluate(() => {
    const host = document.createElement('div');
    host.id = 'lists-root';
    host.style.cssText = 'position:fixed;left:0;top:0;width:380px;height:800px;z-index:9999;display:flex;flex-direction:column;background:#fff';
    document.body.appendChild(host);
    const item = (id, kind, title) => ({ id, kind, title, when: 'today', scopeCount: 1 });
    ReactDOM.createRoot(host).render(React.createElement(window.StudioListView, {
      includedCount: 1, reviewItems: [], llmConfigured: true, onGenerate() {}, onOpenSaved() {},
      savedItems: [item('a', 'summary', 'Opera overview'), item('b', 'note', 'Why leitmotifs recur'), item('c', 'quiz', 'Opera quiz')],
    }));
  });
  const root = page.locator('#lists-root');
  const generated = root.locator('section', { has: page.getByRole('button', { name: 'Generated, 2 items' }) });
  const notes = root.locator('section', { has: page.getByRole('button', { name: 'Notes, 1 item' }) });
  await expect(generated).toContainText('Opera overview');
  await expect(generated).not.toContainText('Why leitmotifs recur');
  await expect(notes).toContainText('Why leitmotifs recur');
  await expect(root.getByRole('button', { name: 'Review, 0 items' })).toBeVisible();
});

test('Settings switches whole-book summaries on the backend', async ({ page }) => {
  let state = true;
  const posts = [];
  await page.route('**/api/config/features', route => {
    if (route.request().method() === 'POST') {
      state = route.request().postDataJSON().whole_book_summary;
      posts.push(state);
    }
    return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ whole_book_summary: state, figure_import: false }) });
  });
  await page.goto('/index.html');
  await page.evaluate(() => {
    const host = document.createElement('div');
    host.id = 'settings-root';
    document.body.appendChild(host);
    ReactDOM.createRoot(host).render(React.createElement(window.SettingsModal, { open: true, onClose() {} }));
  });
  const root = page.locator('#settings-root');
  await root.getByRole('button', { name: /^Sources/ }).click();
  await expect(root.getByRole('switch', { name: /Import figures/ })).toHaveAttribute('aria-checked', 'false');
  const toggle = root.getByRole('switch', { name: /Whole-book summaries/ });
  await expect(toggle).toHaveAttribute('aria-checked', 'true');
  await toggle.click();
  await expect(toggle).toHaveAttribute('aria-checked', 'false');
  expect(posts).toEqual([false]);
});
