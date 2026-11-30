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

test('a quiz question answered right after a mistake is saved as corrected', async ({ page }) => {
  await page.goto('/index.html');
  const answer = async (id, reviewItems, choice) => {
    await page.evaluate(({ id, reviewItems }) => {
      window.__saved = [];
      const host = document.createElement('div');
      host.id = id;
      document.body.appendChild(host);
      ReactDOM.createRoot(host).render(React.createElement(window.QuizPanel, {
        artifact: { id: 'q1', title: 'Quiz', content_json: { questions: [
          { prompt: 'Which key is at the root of a min-heap?', choices: ['A. Smallest', 'B. Largest'], answer: 'A. Smallest' },
        ] } },
        reviewItems,
        onSaveReviewItem: (payload) => { window.__saved.push(payload); return Promise.resolve(payload); },
      }));
    }, { id, reviewItems });
    await page.locator('#' + id).getByText(choice).click();
    await page.locator('#' + id).getByRole('button', { name: /check/i }).click();
    await page.waitForTimeout(200);
    const saved = await page.evaluate(() => window.__saved.map(p => [p.is_mistake, p.is_corrected]));
    await page.evaluate((id) => document.getElementById(id).remove(), id);
    return saved;
  };
  const mistake = [{ artifact_id: 'q1', item_type: 'quiz_question', item_index: 0, is_mistake: true }];

  expect(await answer('quiz-wrong', [], 'Largest')).toEqual([[true, false]]);
  expect(await answer('quiz-right-after', mistake, 'Smallest')).toEqual([[false, true]]);
  expect(await answer('quiz-right-first', [], 'Smallest')).toEqual([]); // never wrong: nothing to record
});
