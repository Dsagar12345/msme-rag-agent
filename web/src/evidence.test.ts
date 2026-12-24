import { describe, expect, it } from 'vitest';
import { evidenceFrom } from './evidence.ts';

const passage = (title: string, text: string) => ({
  title, publisher: 'RBI', date: 'July 2025', changed_since: 'The limit rose in 2026.', text,
});
const search = (...passages: object[]) => ({
  call: { id: 'a', name: 'search_documents', arguments: {} }, result: JSON.stringify({ passages }),
});
const gstReturns = (...months: string[]) => ({
  call: { id: 'b', name: 'get_gst_returns', arguments: {} },
  result: JSON.stringify({ returns: months.map((month) => ({ month, sales: 100, paid_in_cash: 9, days_late: 0 })) }),
});

const healthCheck = {
  call: { id: 'c', name: 'get_financial_health', arguments: {} },
  result: JSON.stringify({ score: 79.7, rating: 'Good', parts: [{ name: 'Growth', score: 50, reason: 'Flat.' }] }),
};

describe('evidenceFrom', () => {
  it('puts the passages of two searches under their documents, each once', () => {
    const { documents } = evidenceFrom([
      search(passage('FAQs', 'one'), passage('Guide', 'two')),
      search(passage('FAQs', 'one'), passage('FAQs', 'three')),
    ]);
    expect(documents.map(({ title, passages }) => [title, passages])).toEqual([
      ['FAQs', ['one', 'three']],
      ['Guide', ['two']],
    ]);
    expect(documents[0]).toMatchObject({ publisher: 'RBI', date: 'July 2025', changedSince: 'The limit rose in 2026.' });
  });

  it('lists each month once, oldest first, when the returns were read twice', () => {
    const { returns } = evidenceFrom([gstReturns('2023-12'), gstReturns('2023-11', '2023-12')]);
    expect(returns.map(({ month }) => month)).toEqual(['2023-11', '2023-12']);
  });

  it('gives the health score with its parts', () => {
    expect(evidenceFrom([healthCheck]).health).toEqual({
      score: 79.7, parts: [{ name: 'Growth', score: 50, reason: 'Flat.' }],
    });
  });

  it.each([
    ['a tool that is still running', null],
    ['a tool that failed', 'Tool error: The vector database is empty.'],
    ['a result that is not JSON', 'passages'],
    ['a result with other fields', '{"rows": []}'],
    ['an empty result', 'null'],
  ])('shows nothing for %s', (_, result) => {
    const tools = ['search_documents', 'get_gst_returns', 'get_financial_health'].map((name) => (
      { call: { id: name, name, arguments: {} }, result }
    ));
    expect(evidenceFrom(tools)).toEqual({ documents: [], returns: [], health: null });
  });
});
