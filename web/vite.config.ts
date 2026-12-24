import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

// The API of this project, which serves the businesses and the MCP tools. Going through the dev server keeps the
// page and its tools on one address, so the browser needs no CORS settings.
const API = 'http://127.0.0.1:8000';

export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/businesses': API, '/mcp': API } },
  test: { environment: 'jsdom' },
});
