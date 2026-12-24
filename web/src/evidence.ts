// Reads what the tools returned in one turn, so the page can show it under the answer: the documents that were found,
// with their dates, and the GST returns that were read.

import { isToolError } from '@tensorpass/aiconnect';
import type { ToolActivity } from '@tensorpass/aiconnect-react';

export interface SourceDocument {
  title: string;
  publisher: string;
  date: string;
  changedSince: string;
  passages: string[];
}

export interface GstReturn {
  month: string;
  sales: number;
  paid_in_cash: number;
  days_late: number;
}

export interface Evidence {
  documents: SourceDocument[];
  returns: GstReturn[];
}

interface Passage {
  title: string;
  publisher: string;
  date: string;
  changed_since: string;
  text: string;
}

// The list a tool returned under `field`, or an empty one while the tool runs, after an error, or if the result holds
// something else.
function listIn<T>(result: string | null, field: string): T[] {
  if (result === null || isToolError(result)) {
    return [];
  }
  try {
    const list = (JSON.parse(result) as Record<string, unknown> | null)?.[field];
    return Array.isArray(list) ? list as T[] : [];
  } catch {
    return [];
  }
}

// A model often searches twice, or reads three months and then twelve. Each document, passage and month is listed once.
export function evidenceFrom(tools: Pick<ToolActivity, 'call' | 'result'>[]): Evidence {
  const documents = new Map<string, SourceDocument>();
  const returns = new Map<string, GstReturn>();

  for (const { call, result } of tools) {
    if (call.name === 'search_documents') {
      for (const { title, publisher, date, changed_since: changedSince, text } of listIn<Passage>(result, 'passages')) {
        const document = documents.get(title) ?? { title, publisher, date, changedSince, passages: [] };
        if (!document.passages.includes(text)) {
          document.passages.push(text);
        }
        documents.set(title, document);
      }
    } else if (call.name === 'get_gst_returns') {
      for (const gstReturn of listIn<GstReturn>(result, 'returns')) {
        returns.set(gstReturn.month, gstReturn);
      }
    }
  }

  return {
    documents: [...documents.values()],
    returns: [...returns.values()].sort((a, b) => a.month.localeCompare(b.month)),
  };
}
