import { fmtInt } from '../lib/format';

/** Import warnings, one per line, with a count of any beyond `limit`. */
export function NoteList({ notes, limit }: { notes: string[]; limit: number }) {
  const more = notes.length - limit;
  return (
    <ul className="note-list">
      {notes.slice(0, limit).map((note, i) => (
        <li key={i}>{note}</li>
      ))}
      {more > 0 && <li>and {fmtInt(more)} more</li>}
    </ul>
  );
}
