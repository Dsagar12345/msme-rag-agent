// The page: a sample business to ask about, and a chat that the visitor's own AI account answers.

import { useEffect, useState } from 'react';
import type { ToolSource } from '@tensorpass/aiconnect';
import { AiChatInline } from '@tensorpass/aiconnect-react';
import { GUARDS, instructionsFor, SUGGESTIONS, TOOL_LABELS } from './assistant.ts';
import { loadBusinesses } from './businesses.ts';
import type { Business } from './businesses.ts';
import { drawEvidence } from './EvidenceList.tsx';

interface BusinessPickerProps {
  businesses: Business[];
  chosen: Business;
  onChoose: (business: Business) => void;
}

function BusinessPicker({ businesses, chosen, onChoose }: BusinessPickerProps) {
  return (
    <fieldset className="businesses">
      <legend>Business</legend>
      <div className="choices">
        {businesses.map((business) => (
          <label key={business.business_id}>
            <input type="radio" name="business" checked={business === chosen} onChange={() => onChoose(business)} />
            <span>{business.name}</span>
          </label>
        ))}
      </div>
      <p className="about">
        {chosen.industry} business in {chosen.state}. The three businesses and all their figures are made up.
      </p>
    </fieldset>
  );
}

export function App({ tools }: { tools: ToolSource }) {
  const [businesses, setBusinesses] = useState<Business[]>([]);
  const [chosen, setChosen] = useState<Business | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  useEffect(() => {
    const request = new AbortController();
    loadBusinesses(request.signal).then((loaded) => {
      setBusinesses(loaded);
      setChosen(loaded[0] ?? null);
    }).catch((error: unknown) => {
      if (!request.signal.aborted) {
        setProblem(error instanceof Error ? error.message : String(error));
      }
    });
    return () => request.abort();
  }, []);

  return (
    <main>
      <header>
        <h1>Ask about GST, loans and government schemes</h1>
        <p>
          Your own AI account writes the answers. It looks them up in official documents and in a small business's GST
          returns, and shows you what it found. <a href="https://github.com/Dsagar12345/msme-rag-agent">See the code on
          GitHub</a>
        </p>
      </header>
      {problem ? <p className="problem" role="alert">{problem}</p> : null}
      {chosen ? (
        <>
          <BusinessPicker businesses={businesses} chosen={chosen} onChoose={setChosen} />
          {/* A key for each business, so that switching starts a conversation of its own. */}
          <AiChatInline key={chosen.business_id} title={chosen.name} system={instructionsFor(chosen)} tools={tools}
            guards={GUARDS} toolLabels={TOOL_LABELS} renderToolResults={drawEvidence}
            intro="What do you want to know?" placeholder="Ask in English, Hindi or Hinglish"
            suggestions={SUGGESTIONS}
            footer={<p>For information only. Check with a chartered accountant before you act on it.</p>} />
        </>
      ) : null}
    </main>
  );
}
