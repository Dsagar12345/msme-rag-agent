// What the visitor's AI is told before the first question, and the limits its answers are held to. The rules are the
// ones src/rag_engine/rag_agent.py gives Gemini, written for a model that looks things up by itself.

import type { GuardPolicy } from '@tensorpass/aiconnect';
import type { Business } from './businesses.ts';

export function instructionsFor(business: Business): string {
  const { name, business_id: id, business_size: size, industry, state } = business;
  return [
    `You help ${name}, a ${size.toLowerCase()} ${industry.toLowerCase()} business in ${state}, India. Its business ID `
      + `is ${id}. It is a made-up sample business.`,
    'Look things up before you answer. For a rule, a loan or a scheme, call search_documents, and write the search in '
      + 'English. For the business\'s own sales or tax, call get_gst_returns. For how the business is doing, call '
      + 'get_financial_health.',
    'Take every fact, figure and rule from what you looked up. If that does not answer the question, say so instead '
      + 'of guessing.',
    'Name the document behind each rule, with its date. If something has changed since the document was published, '
      + 'say what.',
    'Answer in the language and script of the question, also when it is Hindi written in English letters.',
    'Write amounts in rupees with Indian commas, such as ₹1,03,696.',
    'Keep the answer under 250 words, and end with one step the business should take next.',
  ].join('\n');
}

export const GUARDS: GuardPolicy = {
  scope: 'tax, loans, government schemes and the figures of this business',
  // An answer can link to Indian government sites, RBI and MUDRA. AI Connect stops one that links anywhere else.
  allowedLinkHosts: ['gov.in', 'rbi.org.in', 'mudra.org.in'],
  maxInputLength: 1000,
};

// Shown while a tool runs, in place of its name.
export const TOOL_LABELS: Record<string, string> = {
  search_documents: 'Searching the documents',
  list_businesses: 'Listing the businesses',
  get_gst_returns: 'Reading the GST returns',
  get_financial_health: 'Checking the financial health',
};

export const SUGGESTIONS = [
  'How do I apply for a MUDRA loan?',
  'What were my sales last month?',
  'Bank loan ka faisla kitne din mein hota hai?',
];
