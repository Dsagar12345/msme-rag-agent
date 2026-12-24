// Reads what the tools returned in one turn, so the page can show it under the answer: the documents that were found,
// with their dates, the GST returns that were read, and the health score.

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

export interface HealthReport {
  score: number;
  parts: { name: string; score: number; reason: string }[];
}

export interface Evidence {
  documents: SourceDocument[];
  returns: GstReturn[];
  health: HealthReport | null;
}

interface Passage {
  title: string;
  publisher: string;
  date: string;
  changed_since: string;
  text: string;
}

// The fields a tool returned, or none while the tool runs, after an error, or if the result holds something else.
function fieldsOf(result: string | null): Record<string, unknown> {
  if (result === null || isToolError(result)) {
    return {};
  }
  try {
    return (JSON.parse(result) as Record<string, unknown> | null) ?? {};
  } catch {
    return {};
  }
}

const listOf = <T,>(value: unknown): T[] => (Array.isArray(value) ? value as T[] : []);

// A model often searches twice, or reads three months and then twelve. Each document, passage and month is listed once.
export function evidenceFrom(tools: Pick<ToolActivity, 'call' | 'result'>[]): Evidence {
  const documents = new Map<string, SourceDocument>();
  const returns = new Map<string, GstReturn>();
  let health: HealthReport | null = null;

  for (const { call, result } of tools) {
    const fields = fieldsOf(result);
    if (call.name === 'search_documents') {
      for (const { title, publisher, date, changed_since: changedSince, text } of listOf<Passage>(fields.passages)) {
        const document = documents.get(title) ?? { title, publisher, date, changedSince, passages: [] };
        if (!document.passages.includes(text)) {
          document.passages.push(text);
        }
        documents.set(title, document);
      }
    } else if (call.name === 'get_gst_returns') {
      for (const gstReturn of listOf<GstReturn>(fields.returns)) {
        returns.set(gstReturn.month, gstReturn);
      }
    } else if (call.name === 'get_financial_health' && typeof fields.score === 'number') {
      health = { score: fields.score, parts: listOf(fields.parts) };
    }
  }

  return {
    documents: [...documents.values()],
    returns: [...returns.values()].sort((a, b) => a.month.localeCompare(b.month)),
    health,
  };
}
