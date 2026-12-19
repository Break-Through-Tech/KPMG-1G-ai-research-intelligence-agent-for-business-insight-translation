// Display formatting for answers and sources.

// "**Answer:** text" and friends become headings with the text underneath.
const SECTION = /^[ \t]*(?:#{1,6}[ \t]*)?\*\*(Answer|Evidence|Limitations|Business\s+implications)\s*:?\*\*[ \t]*:?[ \t]*/gim;
// The "not covered" reply lists nearest papers as lines indented by two spaces.
const NEAREST_PAPER = /^ {2}(?![-*+] )(\S.*? {2}.+)$/gm;
// Leading spaces are part of the match so the marker sits against the preceding word.
const CITE = /[^\S\n]*\[arXiv:([^\]]+)\]/g;

/** Markdown with each citation turned into a "#cite-N" link, plus the cited ids in order (N - 1). */
export function prepareAnswer(content: string): { markdown: string; order: string[] } {
  const text = content.replace(SECTION, "\n### $1\n\n").replace(NEAREST_PAPER, "- $1");
  const order: string[] = [];
  let markdown = "";
  let last = 0;
  let prevCite: string | null = null;
  for (const m of text.matchAll(CITE)) {
    const between = text.slice(last, m.index);
    const id = m[1].trim();
    last = m.index! + m[0].length;
    if (prevCite === id && between.trim() === "") continue; // same paper cited twice in a row
    if (!order.includes(id)) order.push(id);
    const n = order.indexOf(id) + 1;
    markdown += `${between}[${n}](#cite-${n})`;
    prevCite = id;
  }
  return { markdown: markdown + text.slice(last), order };
}

/** ["11-12", "1-1", "3-3"] -> "1, 3, 11–12" */
export function formatPages(ranges: string[]): string {
  const pages = new Set<number>();
  for (const range of ranges) {
    const [start, end = start] = range.split("-").map(Number);
    for (let p = start; p <= end; p++) pages.add(p);
  }
  const sorted = [...pages].sort((a, b) => a - b);
  const runs: string[] = [];
  for (let i = 0; i < sorted.length; i++) {
    const start = sorted[i];
    while (sorted[i + 1] === sorted[i] + 1) i++;
    runs.push(start === sorted[i] ? `${start}` : `${start}–${sorted[i]}`);
  }
  return runs.join(", ");
}
