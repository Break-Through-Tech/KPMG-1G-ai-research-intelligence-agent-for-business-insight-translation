# AI Research Intelligence Agent for Business Insight Translation

A retrieval-augmented generation (RAG) system that answers business questions from recent AI
research. Ask a question in plain English and it finds the relevant arXiv papers, summarizes what
they found, and explains what it means for the business, with citations back to the papers.

**Host company:** KPMG\
**Program:** Break Through Tech AI Studio, Fall 2026 (Team KPMG 1G)\
**Challenge Advisors:** Abhinav Raghunathan and Ari Krause, KPMG\
**AI Studio Coach:** Alexandra Ladyzhensky, Break Through Tech\
**Status:** Final project, presented December 8, 2026

---

## Project Highlights

- Built an end-to-end RAG pipeline over **50 arXiv papers (6,379 text chunks)**: PDF parsing,
  chunking, embeddings, ChromaDB search and cited LLM answers, plus a chat interface for demos.
- Raised **Recall@5 from 84.6% to 90.4%** and **MRR from 0.761 to 0.835** on a fixed 26-question
  benchmark, mainly by correcting "hub" papers that ranked high for almost every question.
- Improved **citation precision to 89.1%** and **citation recall to 78.5%** with an evidence-first
  prompt that makes the model quote the passage behind each claim.
- Added "not covered" handling so the system declines questions the corpus cannot answer.
- Made retrieval results reproducible: the paper list, benchmark and evaluation scripts are all
  committed, and unit tests cover parsing, retrieval, evaluation, summarization and the API.

---

## Team Members

| Name | GitHub | Contributions |
|---|---|---|
| Arsenii Chan | [@ArseniiChan](https://github.com/ArseniiChan) | Repo and environment setup, parsing and chunking pipeline, baseline RAG pipeline, retrieval evaluation and tuning, arXiv pull script and 50-paper corpus build, first summarization step, retrieval and corpus charts |
| Sarah Khadder | [@skhadder](https://github.com/skhadder) | Evaluation framework: benchmark queries and scoring rubrics; functional chat interface prototype for the final presentation (web UI, API, PDF upload) |
| Amy Weston | [@amyweston](https://github.com/amyweston) | Exploratory data analysis, baseline RAG pipeline, evidence-first summarization with citation checks (`evidence.py`, `evaluate_summaries.py`) |
| Nathanielle Onchengco | [@Nathanielle-dev](https://github.com/Nathanielle-dev) | arXiv corpus collection and metadata |

---

## Project Overview

New AI research comes out on arXiv every day. KPMG teams need to know which papers matter to
their clients and what they mean in business terms, and reading and triaging them by hand does
not scale.

We built a prototype research assistant that does three things:

1. **Retrieve** the papers relevant to a natural-language question
2. **Summarize** what those papers found, quoting the evidence
3. **Translate** the findings into business implications, with citations back to each paper

For KPMG, the goal is less time spent screening papers and answers that can be traced back to a
source, so a person can check them before they reach a client.

Scope is a working prototype with a documented, repeatable evaluation. Out of scope: production
deployment, fine-tuning foundation models, autonomous multi-agent orchestration, and any PII,
regulated, internal or client data. Only public arXiv papers are used.

Success criteria, set by the Challenge Advisors: retrieval relevance, summary accuracy and
clarity, business usefulness, and human validation by KPMG stakeholders.

---

## Milestones

| Month | Milestone | Status |
|---|---|---|
| September | Foundation and baseline RAG: ingest the arXiv corpus, define the evaluation framework, stand up a baseline retrieval pipeline | Done |
| October | Pipeline development and evaluation: retrieval + summarization, prompt engineering for business translation | Done |
| November | Refinement, interaction layer, documentation and final delivery | Done |

Tasks were tracked as GitHub Issues against the matching Milestone and on our
[GitHub Project board](https://github.com/orgs/Break-Through-Tech/projects/224).

---

## Setup and Installation

Requirements: Python 3.10+, and Node 18+ for the chat interface.

**1. Clone and install**

```bash
git clone https://github.com/Break-Through-Tech/KPMG-1G-ai-research-intelligence-agent-for-business-insight-translation.git
cd KPMG-1G-ai-research-intelligence-agent-for-business-insight-translation
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # includes PyTorch, takes a few minutes
```

**2. Add an LLM key**

```bash
cp .env.example .env
```

In `.env`, either set `LLM_PROVIDER=groq` and `GROQ_API_KEY` (free key at
https://console.groq.com/keys), or leave `LLM_PROVIDER` empty and set `GOOGLE_API_KEY` for
Gemini. `.env` is gitignored; never commit a key.

**3. Get the corpus and build the index**

```bash
python src/pull_arxiv.py --ids-from data/metadata.csv   # downloads the 50 papers into data/
python src/parse_and_chunk.py                           # data/*.pdf -> data/processed/chunks.jsonl
python src/build_index.py                               # -> chroma_db/ (first run downloads the embedding model)
```

**4. Ask a question**

```bash
python src/retrieve.py "How are AI agents being evaluated on real computer tasks?" -k 5
python src/summarize.py "How are AI agents being evaluated on real computer tasks?"
```

**5. Run the chat interface** (two terminals, details in [web/README.md](web/README.md))

```bash
uvicorn api:app --app-dir src --port 8000      # terminal 1, from the repo root
cd web && npm install && npm run dev            # terminal 2, then open http://localhost:3000
```

**6. Reproduce the evaluation and charts**

```bash
python src/evaluate_retrieval.py --out-of-scope data/benchmark/out_of_scope.jsonl
python src/plot_eval.py                         # retrieval charts -> docs/figures/
python src/plot_eda.py                          # corpus charts -> docs/figures/
python -m unittest discover -s tests -v
```

Team resources: [shared Colab notebook](https://colab.research.google.com/drive/1XHMbyuiAU2lzfe9NQBzN-Uz2XzLwgiBT)
and [shared Drive folder](https://drive.google.com/drive/folders/1AGX5d8Osa8sMA0KQxRUkUPwzUZWLAVgg).

---

## Repository Structure

```
.
├── data/
│   ├── metadata.csv              # the 50 papers in the corpus (id, title, authors, dates, categories, abstract)
│   ├── benchmark_ids.txt         # the 20 papers the benchmark questions are written about
│   ├── benchmark/                # evaluation questions and scoring rubric (see data/benchmark/README.md)
│   ├── reference_queries.txt     # the advisors' sample user prompts, used by the hub correction
│   └── processed/                # generated chunks and eval output, not committed
├── demo/                         # a paper outside the corpus, for demoing PDF upload
├── docs/
│   ├── eval/                     # evaluation write-ups
│   └── figures/                  # charts drawn by plot_eval.py and plot_eda.py
├── src/                          # pipeline, evaluation and API (see Code Highlights)
├── tests/                        # unit tests
├── web/                          # Next.js chat interface
├── requirements.txt
└── README.md
```

---

## Data Exploration

**Dataset.** 50 recent papers from [arXiv](https://arxiv.org/), all listed under cs.AI, published
Aug 20 to Oct 26, 2026. For each paper we keep the PDF and its metadata: arXiv ID, title, authors,
publication date, categories and abstract (`data/metadata.csv`). The corpus is two groups:

- **20 benchmark papers**, the ones our evaluation questions are written about
- **30 additional papers**, the newest cs.AI papers on Oct 27

Only the 5 seed PDFs are committed (pulled PDFs can be 20 MB or more); `pull_arxiv.py` downloads
the exact same 50 papers from `metadata.csv`, so every teammate indexes an identical corpus.

**Preprocessing.**
- **Text extraction:** `pypdfium2` is the main extractor. `pypdf` joined words on some pages
  ("agentsdo", "Evenautoresearch"), so it is only a fallback for pages pypdfium2 cannot read.
- **Cleaning:** line-break hyphens are rejoined ("learn- ing" becomes "learning") while real
  compounds ("real-world") are kept, and reference lists are cut so bibliographies are not
  indexed. The reference list is now detected in all 50 papers (5 were missed before).
- **Chunking:** 120-word chunks with a 20-word overlap, near-duplicates removed. Result:
  **6,379 chunks**.

**What the exploration showed.**

![Corpus by primary arXiv category](docs/figures/corpus_categories.png)

Every paper is in cs.AI, but only 18 of 50 list it as their primary category. The rest are mostly
robotics (cs.RO), machine learning (cs.LG) and language (cs.CL) papers, so one business question
can match papers from very different fields.

![How many categories each paper is listed under](docs/figures/corpus_crosslisting.png)

43 of 50 papers are cross-listed in two or more categories, so the topics overlap a lot. Retrieval
has to tell apart papers that use similar language.

![Evaluation question sets](docs/figures/benchmark_composition.png)

The benchmark has 26 scored questions (20 single-paper, 6 needing 2 to 4 papers) written the way
a KPMG analyst would ask them, plus 13 questions the corpus cannot answer. The 10 smoke questions
are written from abstracts, so they overstate accuracy and are only used as a sanity check.

---

## Model Development

**Architecture.**

```
arXiv papers -> PDF parsing -> cleaning and chunking -> embeddings -> ChromaDB
                                                                         |
question -> embed -> search with hub correction -> top 8 chunks (max 2 per paper)
                                                                         |
                       LLM (prompt v2, or evidence-first codex_v1) -> cited answer
```

**Choices and why we made them.**

| Stage | Choice | Why |
|---|---|---|
| PDF parsing | `pypdfium2`, `pypdf` as fallback | pypdf alone dropped spaces between words, which broke search on those passages |
| Chunking | 120 words, 20-word overlap | small enough to point at one finding, overlap keeps sentences from being cut in half |
| Embeddings | `all-MiniLM-L6-v2`, centered, with CSLS hub correction | fast on a laptop and free; the correction fixes its main weakness on this corpus (below) |
| Vector store | ChromaDB, exact search | simple local setup; exact search makes every eval run give the same numbers |
| Context sent to the LLM | 8 chunks, at most 2 per paper | guarantees at least 4 papers, which is the most any benchmark question needs |
| Generation | Gemini or Groq (configurable), via LangChain | free tiers that fit a student project; switching providers is one line in `.env` |
| Prompt | v2 (default) and evidence-first `codex_v1` (`--prompt codex_v1`) | v2 writes the sectioned answer with business implications that the chat interface shows; `codex_v1` makes the model quote an exact passage for every claim, and the code checks the quote exists |

**Hub correction.** A few generic papers sat close to every question in embedding space. One
survey was in the top 5 for 14 of the 26 benchmark questions. We center the embeddings on the
corpus mean and penalize each chunk by how close it sits to typical user questions (CSLS,
Conneau et al., 2018, using the advisors' sample prompts). It needs no new model and adds no
query time.

**Tried and dropped:** BM25 hybrid search (better Recall@1, worse Recall@5), a cross-encoder
reranker (worse and 4.7 s per query), bge-small and bge-reranker-base, and prepending titles to
chunks. Full numbers are in [docs/eval/retrieval_tuning_nov.md](docs/eval/retrieval_tuning_nov.md).

---

## Code Highlights

| File | What it does |
|---|---|
| `src/pull_arxiv.py` | Downloads papers and metadata from arXiv; `--ids-from` pulls a fixed list so the whole team indexes the same corpus |
| `src/parse_and_chunk.py` | Extracts text from each PDF, cleans it, removes reference lists and writes overlapping chunks |
| `src/build_index.py` | Embeds the chunks, applies the hub correction and stores them in ChromaDB |
| `src/retrieve.py` | Exact top-k search over the index, with a per-paper cap and a relevance floor for out-of-scope questions |
| `src/summarize.py` | Turns a question and its retrieved chunks into a cited answer; supports Gemini, Groq and Ollama |
| `src/evidence.py` | The evidence-first prompt and the check that every quoted excerpt really appears in a passage |
| `src/evaluate_retrieval.py` | Scores retrieval with Recall@k and MRR against the benchmark, and checks out-of-scope handling |
| `src/evaluate_summaries.py` | Runs the summarization benchmark and computes citation precision and recall |
| `src/api.py` | FastAPI layer used by the chat interface: `/chat`, `/upload`, `/papers` |
| `web/` | Next.js chat interface with numbered citations, source cards and drag-and-drop PDF upload |
| `src/plot_eval.py`, `src/plot_eda.py` | Draw the charts in this README from the eval output and the committed data |

---

## Results and Key Findings

**Retrieval** on the 26-question benchmark (same corpus, questions and embedding model in every
column):

| Metric | Oct 27 baseline | Nov 3 (hub correction) | Nov 10 (final, fixed parser) |
|---|---|---|---|
| Recall@1 | 0.542 | 0.696 | 0.657 |
| Recall@3 | 0.814 | 0.853 | 0.875 |
| Recall@5 | 0.846 | 0.904 | **0.904** |
| MRR | 0.761 | 0.854 | **0.835** |

![Retrieval scores before and after](docs/figures/before_after.png)

![Where the first relevant paper ranked](docs/figures/first_correct_rank.png)

**Summarization.** The evidence-first prompt (`codex_v1`) raised citation precision to **89.13%** (+4.28
points) and citation recall to **78.53%** (+4.81 points) over the earlier prompt, as reported in
our final presentation. These were measured with `evaluate_summaries.py`.

**Context sent to the LLM.** On multi-paper questions, the share of relevant papers that reach the
model went from 0.278 to 0.625 after switching to 8 chunks with at most 2 per paper.

**Out-of-scope questions.** No retrieval score cleanly separates the 13 unanswerable questions
from real ones. A conservative floor stops the clearest cases (3 of 13) without blocking any real
question, and the prompt is instructed to decline the rest when the passages do not answer
them.

---

## Discussion and Reflection

**What worked**
- Fixing the PDF text before tuning anything else. pypdf was joining words ("agentsdo"), which
  made some passages hard to find and put garbled text in answers. After the parser fix, one
  paper (G-CARL) went from 25 usable chunks to 58.
- Freezing the 26 benchmark questions on Oct 15. Every change after that was scored on the same
  test, so we could tell a real gain from noise.
- Looking at which papers came back for the wrong questions. That is how we found the hub
  papers, and the fix for them helped more than any reranker we tried.
- Making the model quote its evidence. Answers became easier to check, and citation precision
  and recall both went up.

**What did not work**
- BM25 hybrid search and rerankers. Each one improved one metric and hurt another, or made
  queries much slower.
- Scores dipped slightly after the parser fix (MRR 0.854 to 0.835). On 26 questions, differences
  under about 0.03 MRR are noise, and we kept the fix because users and the LLM now get correct
  text.
- Detecting out-of-scope questions by retrieval score alone. The scores overlap with real
  questions, so the prompt has to do part of the job.
- Some misses are labeling gaps, not retrieval errors. The answer keys were written before the 30
  papers were added on Oct 27, and a few of those papers also answer the broad questions.

**What we learned**
- PDF extraction and chunking affect everything downstream, including retrieval quality.
- A fixed benchmark makes improvements visible and reproducible.
- Evidence-grounded prompts help, but a person still has to review the answers.

---

## Next Steps

- **Automate ingestion** of newly published papers so the corpus stays current
- **Improve reliability:** query rewriting for business-worded questions that miss (q08, q20),
  better handling of out-of-scope questions, and human scoring of answers on the 1 to 5 accuracy
  and usefulness rubrics
- **Grow the benchmark** with real questions from KPMG user testing and review the proposed label
  additions
- **Move generation to KPMG's approved AI API** to meet internal security, governance and
  infrastructure requirements

---

## License

<!-- License intentionally left blank. -->

---

## Acknowledgements

Thank you to Abhinav Raghunathan at KPMG for advising this project, to our AI Studio Coach
Alexandra Ladyzhensky, and to the Break Through Tech AI Studio team for their support.

Special thanks to **Ari Krause, AI Architect at KPMG**, for advising and supporting this project.
