"use client";
import { useEffect, useRef } from "react";
import Markdown, { type Components } from "react-markdown";
import { prepareAnswer } from "@/lib/answer";
import type { Message, Source } from "@/lib/types";
import SourceCard from "./SourceCard";

const STARTERS = [
  "Can AI agents design better training algorithms, and how would you benchmark that?",
  "How can we learn reusable, auditable models of how employees do their work from screen activity?",
  "When is it worth paying for a better estimate before routing a query to a specialist model?",
];

function groupByPaper(sources: Source[]): Map<string, Source[]> {
  const map = new Map<string, Source[]>();
  for (const s of sources) map.set(s.arxivId, [...(map.get(s.arxivId) ?? []), s]);
  return map;
}

const heading: Components["h3"] = ({ children }) => (
  // data-section lets globals.css style each part of the answer.
  <h3
    data-section={String(children).trim().toLowerCase().replace(/\s+/g, "-")}
    className="pt-4 font-sans text-sm font-semibold text-black/85 first:pt-0"
  >
    {children}
  </h3>
);

/** Tailwind resets browser defaults, so headings and lists are styled here. */
function answerComponents(order: string[], byPaper: Map<string, Source[]>, anchor: (id: string) => string): Components {
  return {
    h1: heading,
    h2: heading,
    h3: heading,
    h4: heading,
    ul: ({ children }) => <ul className="list-disc space-y-1 pl-5">{children}</ul>,
    ol: ({ children }) => <ol className="list-decimal space-y-1 pl-5">{children}</ol>,
    a: ({ href, children }) => {
      if (!href?.startsWith("#cite-")) {
        return <a href={href} target="_blank" rel="noreferrer" className="underline">{children}</a>;
      }
      const n = Number(href.slice("#cite-".length));
      const id = order[n - 1];
      const source = byPaper.get(id)?.[0];
      return (
        // An inline link, not a button, so the line can't wrap between a word and its marker.
        <sup>
          <a
            href={`#${anchor(id)}`}
            onClick={(e) => {
              e.preventDefault();
              document.getElementById(anchor(id))?.scrollIntoView({ behavior: "smooth", block: "center" });
            }}
            title={source?.title ?? `arXiv:${id} (not retrieved)`}
            className="rounded bg-black/5 px-0.5 font-sans text-[11px] font-medium text-[var(--accent)] hover:bg-black/10"
          >
            {n}
          </a>
        </sup>
      );
    },
  };
}

function AssistantMessage({ m }: { m: Message }) {
  const { markdown, order } = prepareAnswer(m.content);
  const byPaper = groupByPaper(m.sources ?? []);
  const anchor = (id: string) => `cite-${m.id}-${order.indexOf(id) + 1}`;
  const components = answerComponents(order, byPaper, anchor);
  const cited = order.filter((id) => byPaper.has(id));
  const uncited = [...byPaper.keys()].filter((id) => !order.includes(id));

  return (
    <div className="space-y-2">
      <div className="answer space-y-2 font-serif text-[16px] leading-relaxed">
        <Markdown components={components}>{markdown}</Markdown>
      </div>
      {m.warning && <div className="rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-900">{m.warning}</div>}
      {cited.map((id) => (
        <SourceCard key={id} n={order.indexOf(id) + 1} anchor={anchor(id)} sources={byPaper.get(id)!} />
      ))}
      {uncited.length > 0 && (
        <details>
          <summary className="cursor-pointer pt-1 text-xs text-black/40 hover:text-black/70">
            Also retrieved ({uncited.length})
          </summary>
          <div className="mt-2 space-y-2">
            {uncited.map((id) => <SourceCard key={id} sources={byPaper.get(id)!} />)}
          </div>
        </details>
      )}
    </div>
  );
}

type Props = {
  messages: Message[];
  loading: boolean;
  error: string | null;
  onRetry: () => void;
  onStarter: (q: string) => void;
};

export default function MessageList({ messages, loading, error, onRetry, onStarter }: Props) {
  const endRef = useRef<HTMLDivElement>(null);
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, loading, error]);

  if (messages.length === 0 && !loading) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center px-6 text-center">
        <p className="text-lg text-black/80">Ask about recent AI research</p>
        <p className="mt-1 text-sm text-black/50">Get findings and business implications, cited to arXiv papers.</p>
        <div className="mt-6 grid w-full max-w-2xl gap-2">
          {STARTERS.map((q) => (
            <button
              key={q}
              onClick={() => onStarter(q)}
              className="rounded-xl border border-black/10 bg-white px-4 py-3 text-left text-sm text-black/70 hover:border-black/25"
            >{q}</button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto">
      <div className="mx-auto max-w-3xl space-y-5 px-6 py-6">
        {messages.map((m) =>
          m.role === "user" ? (
            <div key={m.id} className="flex flex-col items-end gap-1.5">
              {m.attachments?.map((name, i) => (
                <div key={i} className="flex max-w-[75%] items-center gap-1.5 rounded-lg border border-black/10 bg-white px-2.5 py-1.5 text-xs text-black/70">
                  <span aria-hidden>📄</span>
                  <span className="truncate">{name}</span>
                </div>
              ))}
              <div className="max-w-[75%] whitespace-pre-wrap rounded-2xl bg-white px-4 py-2 text-[15px] shadow-[0_0_0_0.5px_rgba(0,0,0,0.12)]">
                {m.content}
              </div>
            </div>
          ) : (
            <AssistantMessage key={m.id} m={m} />
          )
        )}
        {loading && <div className="animate-pulse text-sm text-black/45">Searching papers and writing an answer…</div>}
        {error && (
          <div className="flex items-center gap-3 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
            {error}
            <button onClick={onRetry} className="ml-auto underline">Retry</button>
          </div>
        )}
        <div ref={endRef} />
      </div>
    </div>
  );
}
