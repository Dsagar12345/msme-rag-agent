// What the AI looked up for an answer: the GST returns as a table, and each document with its date on it, since some
// of them are years old. A document opens to show the passages that were found in it.

import type { ChatTurn } from '@tensorpass/aiconnect-react';
import { evidenceFrom } from './evidence.ts';
import type { GstReturn, SourceDocument } from './evidence.ts';

const rupees = new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 });
const monthName = new Intl.DateTimeFormat('en-IN', { month: 'short', year: 'numeric', timeZone: 'UTC' });

function filedText(daysLate: number): string {
  if (daysLate === 0) {
    return 'On time';
  }
  return daysLate === 1 ? '1 day late' : `${daysLate} days late`;
}

function ReturnsTable({ returns }: { returns: GstReturn[] }) {
  return (
    <div className="returns">
      <table>
        <caption>GST returns</caption>
        <thead>
          <tr><th scope="col">Month</th><th scope="col">Sales</th><th scope="col">GST paid</th><th scope="col">Filed</th></tr>
        </thead>
        <tbody>
          {returns.map(({ month, sales, paid_in_cash: paid, days_late: daysLate }) => (
            <tr key={month}>
              <th scope="row">{monthName.format(new Date(`${month}-01T00:00:00Z`))}</th>
              <td>{rupees.format(sales)}</td>
              <td>{rupees.format(paid)}</td>
              <td className={daysLate > 0 ? 'late' : undefined}>{filedText(daysLate)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function DocumentItem({ document }: { document: SourceDocument }) {
  const { title, publisher, date, changedSince, passages } = document;
  return (
    <li className="document">
      <span className="stamp">{date === 'undated' ? 'No date' : date}</span>
      <div>
        <p className="document-title">{title} <span>{publisher}</span></p>
        {changedSince ? <p className="changed">{changedSince}</p> : null}
        <details>
          <summary>{passages.length === 1 ? 'Read the passage' : `Read ${passages.length} passages`}</summary>
          {passages.map((passage) => <blockquote key={passage}>{passage}</blockquote>)}
        </details>
      </div>
    </li>
  );
}

// Null when nothing was looked up, so the chat leaves no gap under the answer.
export function drawEvidence(turn: Pick<ChatTurn, 'tools'>) {
  const { documents, returns } = evidenceFrom(turn.tools);
  if (documents.length === 0 && returns.length === 0) {
    return null;
  }
  return (
    <section className="evidence" aria-label="Looked up for this answer">
      <h3>Looked up for this answer</h3>
      {returns.length > 0 ? <ReturnsTable returns={returns} /> : null}
      {documents.length > 0 ? (
        <ul>{documents.map((document) => <DocumentItem key={document.title} document={document} />)}</ul>
      ) : null}
    </section>
  );
}
