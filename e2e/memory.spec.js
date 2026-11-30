const { test, expect } = require('@playwright/test');

test('an answer shows its study-record reminder, and a proposed note is stored only on Remember', async ({ page }) => {
  const saved = [];
  await page.route('**/api/memory/entries', route => {
    saved.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ id: 'e1', text: 'x' }) });
  });
  await page.goto('/index.html');
  await page.evaluate(() => {
    const Harness = () => {
      const [chat, setChat] = React.useState([
        { id: 'a1', role: 'assistant', text: 'A heap keeps its smallest key on top.', citations: [],
          _reminders: [{ document_id: 'd1', section_path: 'Chapter 9 > 9.3 Heaps', mistakes: 2 }] },
        { id: 'a2', role: 'assistant', text: 'I can remember this for future answers:', citations: [],
          _memoryProposal: 'The user is a beginner.' },
      ]);
      return React.createElement(window.ChatCenter, {
        chat, setChat, thinking: false, setThinking: () => {}, onSend: () => {},
        includedCount: 1, totalSources: 1, prompts: [], sourceDocumentIds: ['d1'],
        draftInput: '', setDraftInput: () => {}, llmConfigured: true,
      });
    };
    const host = document.createElement('div');
    host.id = 'memory-root';
    document.body.appendChild(host);
    ReactDOM.createRoot(host).render(React.createElement(Harness));
  });
  const root = page.locator('#memory-root');
  await expect(root.getByTestId('memory-reminder')).toContainText('2 uncorrected quiz mistakes in "Chapter 9 > 9.3 Heaps"');

  expect(saved).toEqual([]);
  await root.getByRole('button', { name: 'Remember' }).click();
  await expect(root.getByText('Remembered: The user is a beginner.')).toBeVisible();
  await expect(root.getByRole('button', { name: 'Remember' })).toHaveCount(0);
  expect(saved).toEqual([{ text: 'The user is a beginner.' }]);
});
