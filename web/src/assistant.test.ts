import { validateAnswer } from '@tensorpass/aiconnect';
import { describe, expect, it } from 'vitest';
import { GUARDS, instructionsFor } from './assistant.ts';

const check = (answer: string) => validateAnswer(answer, { policy: GUARDS, origin: 'http://localhost:5173' });

describe('the links an answer may give', () => {
  it.each(['https://udyamregistration.gov.in', 'https://www.gst.gov.in/help', 'https://www.rbi.org.in',
    'https://www.mudra.org.in'])('allows %s', (link) => {
    expect(check(`Apply at ${link} today.`)).toEqual({ ok: true });
  });

  it.each(['https://udyam-registration.example', 'https://gov.in.example', 'https://notgov.in'])(
    'stops %s', (link) => {
      expect(check(`Apply at ${link} today.`)).toMatchObject({ ok: false, reason: 'link' });
    });
});

it('tells the AI which business it is helping', () => {
  const instructions = instructionsFor({
    business_id: 'BIZ002', name: 'Patel Electronics', industry: 'Electronics', state: 'Gujarat', business_size: 'Small',
  });
  expect(instructions).toContain('Patel Electronics, a small electronics business in Gujarat');
  expect(instructions).toContain('BIZ002');
});
