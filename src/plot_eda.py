"""Draw the corpus and benchmark charts used in the README's Data Exploration section.

    python src/plot_eda.py            # -> docs/figures/

Reads only committed files, so it runs without the PDFs or an index:
    data/metadata.csv                 one row per paper in the corpus
    data/benchmark_ids.txt            the 20 papers the benchmark questions are written about
    data/benchmark/*.jsonl            benchmark, out-of-scope and smoke questions

Charts:
    corpus_categories.png     papers per primary arXiv category, split into benchmark papers and the Oct 27 additions
    corpus_crosslisting.png   how many arXiv categories each paper is listed under
    benchmark_composition.png the four question sets and what each one tests

Rerun after any change to the corpus or the benchmark so the figures match the README.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"
BENCHMARK_COLOR = "#2a78d6"
ADDED_COLOR = "#a9a8a3"
OUT_OF_SCOPE_COLOR = "#eb6834"


def load_metadata(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def count_lines(path: Path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def question_counts(benchmark_dir: Path) -> dict[str, int]:
    single = multi = 0
    with open(benchmark_dir / "questions.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if len(row["relevant_arxiv_ids"]) > 1:
                    multi += 1
                else:
                    single += 1
    return {
        "Single-paper": single,
        "Multi-paper": multi,
        "Out of scope": count_lines(benchmark_dir / "out_of_scope.jsonl"),
        "Smoke (from abstracts)": count_lines(benchmark_dir / "smoke_questions.jsonl"),
    }


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)


def plot_categories(rows: list[dict], benchmark_ids: set[str], out: Path, plt) -> None:
    bench = Counter(r["primary_category"] for r in rows if r["arxiv_id"] in benchmark_ids)
    added = Counter(r["primary_category"] for r in rows if r["arxiv_id"] not in benchmark_ids)
    cats = sorted(set(bench) | set(added), key=lambda c: (bench[c] + added[c], c))

    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=SURFACE)
    style_axes(ax)
    b = [bench[c] for c in cats]
    a = [added[c] for c in cats]
    ax.barh(cats, b, color=BENCHMARK_COLOR, label=f"Benchmark papers ({sum(b)})")
    ax.barh(cats, a, left=b, color=ADDED_COLOR, label=f"Added Oct 27 ({sum(a)})")
    for i, c in enumerate(cats):
        ax.text(bench[c] + added[c] + 0.3, i, str(bench[c] + added[c]), va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("Papers", color=TEXT_MUTED)
    ax.set_title(f"Corpus by primary arXiv category ({len(rows)} papers)", color=TEXT, loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.annotate(
        "Only 18 of 50 papers are primarily cs.AI. The rest are listed\n"
        "in cs.AI as a secondary category, so the corpus spans robotics,\n"
        "language and ML papers, not just core AI.",
        xy=(0.98, 0.42), xycoords="axes fraction", ha="right", fontsize=8.5, color=TEXT_MUTED,
    )
    fig.tight_layout()
    fig.savefig(out / "corpus_categories.png", dpi=150)
    plt.close(fig)


def plot_crosslisting(rows: list[dict], out: Path, plt) -> None:
    counts = Counter(len(r["categories"].split(";")) for r in rows)
    xs = list(range(1, max(counts) + 1))
    ys = [counts.get(x, 0) for x in xs]

    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    style_axes(ax)
    ax.bar([str(x) for x in xs], ys, color=BENCHMARK_COLOR, width=0.6)
    for x, y in zip(xs, ys):
        ax.text(x - 1, y + 0.4, str(y), ha="center", fontsize=9, color=TEXT)
    ax.set_xlabel("arXiv categories a paper is listed under", color=TEXT_MUTED)
    ax.set_ylabel("Papers", color=TEXT_MUTED)
    multi = sum(y for x, y in zip(xs, ys) if x > 1)
    ax.set_title(f"{multi} of {len(rows)} papers are cross-listed", color=TEXT, loc="left")
    ax.annotate(
        "Every paper is listed in cs.AI, and most also sit in one\n"
        "or two other fields (robotics, NLP, ML). Topics overlap,\n"
        "so retrieval has to separate papers that look alike.",
        xy=(0.98, 0.70), xycoords="axes fraction", ha="right", fontsize=8.5, color=TEXT_MUTED,
    )
    fig.tight_layout()
    fig.savefig(out / "corpus_crosslisting.png", dpi=150)
    plt.close(fig)


def plot_benchmark(counts: dict[str, int], out: Path, plt) -> None:
    notes = {
        "Single-paper": "one paper\nshould come back",
        "Multi-paper": "2 to 4 papers\nshould come back",
        "Out of scope": "corpus can't answer,\nshould be declined",
        "Smoke (from abstracts)": "sanity check only,\noverstates accuracy",
    }
    labels = [f"{k}\n{notes[k]}" for k in counts]
    values = list(counts.values())
    colors = [BENCHMARK_COLOR, BENCHMARK_COLOR, OUT_OF_SCOPE_COLOR, ADDED_COLOR]

    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURFACE)
    style_axes(ax)
    bars = ax.bar(range(len(values)), values, color=colors, width=0.6)
    ax.set_xticks(range(len(values)), labels, fontsize=8.5)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.4, str(value), ha="center", fontsize=10, color=TEXT)
    ax.set_ylabel("Questions", color=TEXT_MUTED)
    ax.set_title("Evaluation question sets (26 scored + 13 out of scope)", color=TEXT, loc="left")
    ax.set_ylim(0, max(values) + 3)
    fig.tight_layout()
    fig.savefig(out / "benchmark_composition.png", dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    parser.add_argument("--benchmark-ids", type=Path, default=Path("data/benchmark_ids.txt"))
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data/benchmark"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load_metadata(args.metadata)
    benchmark_ids = set(args.benchmark_ids.read_text(encoding="utf-8").split())
    args.out.mkdir(parents=True, exist_ok=True)
    plot_categories(rows, benchmark_ids, args.out, plt)
    plot_crosslisting(rows, args.out, plt)
    plot_benchmark(question_counts(args.benchmark_dir), args.out, plt)
    print(f"wrote 3 charts to {args.out}/")


if __name__ == "__main__":
    main()
