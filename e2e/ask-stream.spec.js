const { test, expect } = require('@playwright/test');

const sse = (events) => events.map(e => `data: ${JSON.stringify(e)}\n\n`).join('');

test('streamed ask delivers step and token events, then the final result', async ({ page }) => {
  await page.route('**/api/ask/stream', route => route.fulfill({
    status: 200,
    contentType: 'text/event-stream',
    body: sse([
      { type: 'step', reasoning: '', label: 'Searching for "aura"' },
      { type: 'step', reasoning: 'Need the essay itself.', label: 'Reading Chapter 8' },
      { type: 'token', text: 'The aura ' },
      { type: 'token', text: 'declines.' },
      { type: 'done', result: { answer: 'The aura declines. [S1]', agent_status: 'completed', citations: [] } },
    ]),
  }));
  await page.goto('/index.html');

  const out = await page.evaluate(async () => {
    const events = [];
    const result = await window.FOLIO_API.ask('q', 'nb', ['d1'], 10, [], { onEvent: e => events.push(e) });
    return { events, result };
  });
  expect(out.events.map(e => e.type)).toEqual(['step', 'step', 'token', 'token']);
  expect(out.events[1].reasoning).toBe('Need the essay itself.');
  expect(out.result.answer).toBe('The aura declines. [S1]');
});

test('stream error event rejects the ask', async ({ page }) => {
  await page.route('**/api/ask/stream', route => route.fulfill({
    status: 200, contentType: 'text/event-stream',
    body: sse([{ type: 'error', message: 'LLM API call failed: boom' }]),
  }));
  await page.goto('/index.html');
  const message = await page.evaluate(() =>
    window.FOLIO_API.ask('q', 'nb', ['d1'], 10, [], { onEvent: () => {} }).then(() => 'resolved', e => e.message));
  expect(message).toBe('LLM API call failed: boom');
});

test('ReAct steps render collapsed to one line and expand to the reasoning', async ({ page }) => {
  await page.goto('/index.html');
  await page.evaluate(() => {
    const host = document.createElement('div');
    host.id = 'steps-root';
    document.body.appendChild(host);
    const chat = [
      { id: 'u1', role: 'user', text: 'What is the aura?' },
      { id: 'a1', role: 'assistant', text: 'The aura declines.', citations: [],
        _steps: [{ label: 'Searching for "aura"', reasoning: '' },
                 { label: 'Reading Chapter 8', reasoning: 'Need the essay itself.' }] },
    ];
    ReactDOM.createRoot(host).render(React.createElement(window.ChatCenter, {
      chat, setChat: () => {}, thinking: false, setThinking: () => {}, onSend: () => {},
      includedCount: 1, totalSources: 1, prompts: [], sourceDocumentIds: ['d1'],
      draftInput: '', setDraftInput: () => {}, llmConfigured: true,
    }));
  });
  const summary = page.locator('#steps-root summary', { hasText: 'Looked in 2 places' });
  await expect(summary).toBeVisible();
  await expect(page.locator('#steps-root').getByText('Need the essay itself.')).toBeHidden();
  await summary.click();
  await expect(page.locator('#steps-root').getByText('Need the essay itself.')).toBeVisible();
});

test('a streaming message that starts empty renders its text once tokens arrive', async ({ page }) => {
  await page.goto('/index.html');
  await page.evaluate(() => {
    const host = document.createElement('div');
    host.id = 'stream-root';
    document.body.appendChild(host);
    const root = ReactDOM.createRoot(host);
    const render = (text) => root.render(React.createElement(window.ChatCenter, {
      chat: [{ id: 'u1', role: 'user', text: 'q' },
             { id: 'a1', role: 'assistant', text, citations: [], _streaming: true,
               _steps: [{ label: 'Searching', reasoning: '' }] }],
      setChat: () => {}, thinking: true, setThinking: () => {}, onSend: () => {},
      includedCount: 1, totalSources: 1, prompts: [], sourceDocumentIds: ['d1'],
      draftInput: '', setDraftInput: () => {}, llmConfigured: true,
    }));
    render('');
    setTimeout(() => render('The aura declines.'), 100);
  });
  await expect(page.locator('#stream-root').getByText('The aura declines.')).toBeVisible();
});

test('selecting text in an answer offers Quote, which puts it in the composer', async ({ page }) => {
  await page.goto('/index.html');
  await page.evaluate(() => {
    const Harness = () => {
      const [draft, setDraft] = React.useState('Why?');
      return React.createElement(window.ChatCenter, {
        notebookTitle: 'Quote test', includedCount: 1, totalSources: 1, prompts: [],
        chat: [{ id: 'a1', role: 'assistant', text: 'Leitmotifs recur across the whole cycle.' }],
        setChat() {}, thinking: false, setThinking() {}, onSend(text) { window.__sent = text; },
        draftInput: draft, setDraftInput: setDraft, enterToSend: true, llmConfigured: true,
      });
    };
    const host = document.createElement('div');
    host.id = 'quote-root';
    host.style.cssText = 'position:fixed;inset:0;z-index:9999;background:#fff';
    document.body.appendChild(host);
    ReactDOM.createRoot(host).render(React.createElement(Harness));
  });
  const root = page.locator('#quote-root');
  const answer = root.getByText('Leitmotifs recur across the whole cycle.');
  await answer.selectText();
  await answer.dispatchEvent('mouseup');
  await root.getByRole('button', { name: 'Quote', exact: true }).click();
  // pinned above the composer as a removable card; the draft is untouched
  await expect(root.getByRole('button', { name: 'Remove quote' })).toHaveCount(1);
  await expect(root.locator('textarea')).toHaveValue('Why?');
  await expect(root.locator('textarea')).toBeFocused();
  await expect(root.getByRole('button', { name: 'Quote', exact: true })).toHaveCount(0);

  // sent in front of the question as a "> " block, then cleared
  await root.locator('textarea').press('Enter');
  expect(await page.evaluate(() => window.__sent)).toBe('> Leitmotifs recur across the whole cycle.\n\nWhy?');
  await expect(root.getByRole('button', { name: 'Remove quote' })).toHaveCount(0);

  // a sent question shows its quote as a card, apart from the question
  expect(await page.evaluate(() => window.folioSplitQuotes('> one\n> two\n\n> three\n\nWhy?\n> not a quote')))
    .toEqual({ quotes: ['one\ntwo', 'three'], body: 'Why?\n> not a quote' });
});

test('an answer shows the figures it cites, and only those', async ({ page }) => {
  // a 1x1 PNG served as the figure image
  const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==', 'base64');
  const asked = [];
  await page.route('**/api/figures/*/image', route => {
    asked.push(new URL(route.request().url()).pathname);
    return route.fulfill({ status: 200, contentType: 'image/png', body: png });
  });
  await page.route('**/api/figures/fig-aaa', route => route.fulfill({
    status: 200, contentType: 'application/json',
    body: JSON.stringify({ id: 'fig-aaa', page: 283, caption: 'EXAMPLE 11.5 Opening of Agnus Dei I' }),
  }));
  await page.goto('/index.html');
  await page.evaluate(() => {
    const host = document.createElement('div');
    host.id = 'fig-root';
    host.style.cssText = 'position:fixed;inset:0;z-index:9999;background:#fff;overflow:auto';
    document.body.appendChild(host);
    const cite = (chunk_id, ref_label, text) => ({ chunk_id, ref_label, text, src: 'Music History', loc: 'p. 283', source_type: 'book' });
    ReactDOM.createRoot(host).render(React.createElement(window.ChatCenter, {
      notebookTitle: 'Figures', includedCount: 1, totalSources: 1, prompts: [],
      chat: [{ id: 'a1', role: 'assistant', text: 'The opening is imitative [S2], as the text says [S1].', citations: [
        cite('c1', 'S1', 'Palestrina wrote...'),
        cite('fig-aaa', 'S2', '[Figure on page 283] EXAMPLE 11.5 Opening of Agnus Dei I\nSix staves...'),
        cite('fig-bbb', 'S3', '[Figure on page 300] A portrait'),
      ] }],
      setChat() {}, thinking: false, setThinking() {}, onSend() {},
      draftInput: '', setDraftInput() {}, llmConfigured: true,
    }));
  });
  const figures = page.locator('#fig-root [data-testid="answer-figures"] figure');
  await expect(figures).toHaveCount(1);
  await expect(figures).toContainText('[S2] Music History, p. 283 - EXAMPLE 11.5 Opening of Agnus Dei I');
  // the image really decodes: the page's img-src policy would block a blob: URL
  await expect(figures.locator('img')).toBeVisible();
  await expect.poll(() => figures.locator('img').evaluate(img => img.naturalWidth)).toBe(1);
  expect(asked).toEqual(['/api/figures/fig-aaa/image']);
  await figures.locator('img').click();
  await expect(page.getByRole('dialog', { name: 'Figure' })).toBeVisible();
});
