import { createRoot } from 'react-dom/client';
import { AiConnect, McpToolSource } from '@tensorpass/aiconnect';
import { AiConnectProvider } from '@tensorpass/aiconnect-react';
import '@tensorpass/aiconnect-react/styles.css';
import '@fontsource/anek-latin/latin-600.css';
import '@fontsource/anek-latin/latin-700.css';
import '@fontsource/hind/400.css';
import '@fontsource/hind/600.css';
import { App } from './App.tsx';
import './styles.css';

// Without a site key the page still works for a visitor who has AI Wallet. See .env.example.
const client = new AiConnect({ siteKey: import.meta.env.VITE_TENSORPASS_SITE_KEY || undefined });
const tools = new McpToolSource('/mcp', 'msme-rag-agent-web');

createRoot(document.getElementById('root')!).render(
  <AiConnectProvider client={client} locale="en">
    <App tools={tools} />
  </AiConnectProvider>,
);
