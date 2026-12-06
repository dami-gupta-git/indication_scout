// Renders an agent/supervisor summary string as markdown. Summaries are
// multi-paragraph prose with **bold** section headers and bullet lists, so a
// raw <p> shows literal asterisks and collapses everything onto one line.
// NCT ids and PMIDs in the prose become links.

import ReactMarkdown from "react-markdown";
import { linkIdentifiers } from "./linkIdentifiers";

export function Markdown({ children }: { children: string }) {
  return (
    <div className="markdown">
      <ReactMarkdown
        remarkPlugins={[linkIdentifiers]}
        components={{ a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer">{children}</a> }}
      >
        {children}
      </ReactMarkdown>
    </div>
  );
}
