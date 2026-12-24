// The page with a stand-in for the visitor's AI: it asks for a tool, then answers. The chat, its tool loop and its
// guards are AI Connect's own.

import { AiConnect } from '@tensorpass/aiconnect';
import type { ChatMessage, ToolSource } from '@tensorpass/aiconnect';
import { AiConnectProvider } from '@tensorpass/aiconnect-react';
import { cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { App } from './App.tsx';

const BUSINESSES = [
  { business_id: 'BIZ001', name: 'Sharma Textile Traders', industry: 'Textile', state: 'Delhi', business_size: 'Micro' },
  { business_id: 'BIZ002', name: 'Patel Electronics', industry: 'Electronics', state: 'Gujarat', business_size: 'Small' },
];
const FOUND = JSON.stringify({
  passages: [{
    title: 'FAQs on lending to MSMEs', publisher: 'RBI', date: 'July 2025',
    changed_since: 'Its ₹10 lakh limit rose to ₹20 lakh on 1 April 2026.', text: 'Banks must not ask for collateral.',
  }],
});

// Every request the AI received, as the messages of the conversation so far.
let requests: ChatMessage[][];

function connectAi(answer: string) {
  requests = [];
  const request = async (method: string, params: { messages: ChatMessage[] }, onEvent?: (event: object) => void) => {
    if (method !== 'chat') {
      return { connected: true, providerName: 'Test AI', model: 'test' };
    }
    requests.push(params.messages);
    onEvent?.({ kind: 'start', providerName: 'Test AI', model: 'test' });
    if (params.messages.at(-1)?.role === 'user') {
      const toolCalls = [{ id: 'call_1', name: 'search_documents', arguments: { question: 'collateral' } }];
      return { message: { role: 'assistant', content: '', toolCalls }, finishReason: 'toolCalls', model: 'test' };
    }
    onEvent?.({ kind: 'text', delta: answer });
    return { message: { role: 'assistant', content: answer }, finishReason: 'stop', model: 'test' };
  };
  vi.stubGlobal('aiwallet', { isAIWallet: true, host: 'extension', onLink: () => () => undefined, request });
}

function openPage() {
  const callTool = vi.fn(async () => FOUND);
  const tools: ToolSource = {
    listTools: async () => [{ name: 'search_documents', description: 'Search', inputSchema: { type: 'object' } }],
    callTool,
  };
  render(<AiConnectProvider client={new AiConnect()}><App tools={tools} /></AiConnectProvider>);
  return { callTool, user: userEvent.setup() };
}

async function ask(user: ReturnType<typeof userEvent.setup>, question: string) {
  await user.type(await screen.findByRole('textbox'), question);
  await user.click(screen.getByRole('button', { name: 'Send' }));
}

beforeEach(() => {
  vi.spyOn(console, 'warn').mockImplementation(() => undefined); // AI Connect asks for a site key
  vi.stubGlobal('fetch', async () => Response.json(BUSINESSES));
});

afterEach(() => {
  cleanup();
  sessionStorage.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

it('shows the answer with the documents it was looked up in', async () => {
  connectAi('No, banks must not ask for collateral.');
  const { callTool, user } = openPage();
  await ask(user, 'Can a bank ask for collateral?');

  expect(await screen.findByText('No, banks must not ask for collateral.')).toBeTruthy();
  expect(callTool).toHaveBeenCalledWith('search_documents', { question: 'collateral' }, expect.anything());

  const evidence = within(screen.getByRole('region', { name: 'Looked up for this answer' }));
  expect(evidence.getByText('July 2025')).toBeTruthy();
  expect(evidence.getByText('Its ₹10 lakh limit rose to ₹20 lakh on 1 April 2026.')).toBeTruthy();

  // The AI read what the tool found before it answered.
  expect(JSON.stringify(requests[1]?.at(-1))).toContain('Banks must not ask for collateral.');
});

it('replaces an answer that links to a site outside the list', async () => {
  connectAi('Apply at https://udyam-registration.example today.');
  const { user } = openPage();
  await ask(user, 'Where do I register?');

  await waitFor(() => expect(document.querySelector('.aic-answer[data-blocked]')).toBeTruthy());
  expect(document.body.textContent).not.toContain('udyam-registration.example');
});

it('starts a conversation about the business that is chosen', async () => {
  connectAi('Yes.');
  const { user } = openPage();
  await user.click(await screen.findByRole('radio', { name: 'Patel Electronics' }));
  expect(screen.getByText(/Electronics business in Gujarat/)).toBeTruthy();

  await ask(user, 'How am I doing?');
  await screen.findByText('Yes.');
  expect(requests[0]?.[0]?.content).toContain('You help Patel Electronics');
});

it('shows what the API says when it is not ready', async () => {
  vi.stubGlobal('fetch', async () => Response.json({ detail: 'Sample data not found.' }, { status: 503 }));
  openPage();
  expect((await screen.findByRole('alert')).textContent).toBe('Sample data not found.');
  expect(screen.queryByRole('textbox')).toBeNull();
});
