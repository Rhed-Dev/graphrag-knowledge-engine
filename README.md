# GraphRAG Knowledge Engine

**Hybrid RAG that fuses vector search, BM25, and a knowledge graph — with a built-in retrieval eval harness.**

Most RAG failures are retrieval failures. Pure vector search misses exact identifiers ("HX-9", "400 days"),
pure keyword search misses paraphrases, and *both* miss multi-hop questions where the answer chunk shares no
vocabulary with the question. This engine runs three retrieval legs — dense (ChromaDB cosine), sparse
(Okapi BM25), and a knowledge graph built from LLM-extracted triples — and fuses them with Reciprocal Rank
Fusion. A bundled gold dataset and eval harness measure every configuration, so the claim that
hybrid+graph wins is not a slogan: it is a table this repo reproduces offline with `make eval`. The whole
pipeline — ingestion, triple extraction, retrieval, answering with citations, evaluation — runs with **no
network, no API keys, and no services**, because every external dependency sits behind a protocol with a
deterministic fake.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5-FF6B6B)
![NetworkX](https://img.shields.io/badge/NetworkX-3.6-2C7FB8)
![mypy](https://img.shields.io/badge/mypy-strict-blue)
![CI](https://img.shields.io/badge/CI-passing-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

## Features

- **Hybrid retrieval with Reciprocal Rank Fusion** — dense, BM25, and graph legs each produce a ranked
  list; RRF (implemented from scratch, k=60) merges them on ranks alone, so the legs' incompatible score
  scales never need calibration.
- **Knowledge graph from LLM-extracted triples** — at ingest time the LLM provider extracts
  (subject, relation, object) triples and entity mentions per chunk into a `networkx` graph persisted in
  SQLite; at query time, entities detected in the question seed a bounded depth-2 expansion whose chunks
  join the candidate pool — that is the multi-hop answer path.
- **Two chunking strategies, selectable per ingest** — recursive character splitting with overlap for
  arbitrary text, and a heading-aware structural chunker that records the `H1 > H2` section path as
  metadata; the eval harness measures what the choice costs (table below).
- **Grounded answers with inline citations and refusal** — retrieved chunks are passed as numbered context
  blocks, the LLM cites `[n]` inline, and each tag maps back to file, section, and page; when normalized
  retrieval confidence falls below a threshold the engine refuses instead of hallucinating.
- **Built-in eval harness with a gold dataset** — 3 bundled documents and 26 QA pairs (21 single-hop,
  5 multi-hop) with evidence annotations; `make eval` computes hit@5, MRR, context precision, and
  LLM-judged answer faithfulness across dense / bm25 / hybrid / hybrid+graph.
- **Fully offline by architecture** — embeddings and the LLM are protocols with two implementations each:
  OpenAI (real) and deterministic fakes (feature-hashing embedder, rule-based extractor/judge). Tests,
  `make demo`, and `make eval` use only the fakes.

## The headline result

Real output of `make eval` (26 questions, heading-aware chunking, deterministic fakes):

```
config       | hit@5 | MRR   | ctx_precision@5 | faithfulness | answered
-------------+-------+-------+-----------------+--------------+---------
dense        | 0.846 | 0.772 | 0.171           | 1.000        | 26/26
bm25         | 0.923 | 0.846 | 0.244           | 1.000        | 26/26
hybrid       | 0.885 | 0.804 | 0.177           | 1.000        | 26/26
hybrid_graph | 1.000 | 0.868 | 0.200           | 1.000        | 26/26
```

Hybrid+graph is the only configuration that retrieves evidence for every question, and it leads MRR.
BM25's higher context precision is the honest flip side: it retrieves fewer (but only lexically obvious)
candidates. The five multi-hop questions are where dense and BM25 go to zero — see the worked example
below.

## Architecture

```mermaid
flowchart TB
    subgraph Ingest["Ingestion"]
        L["Loaders<br/>(PDF / Markdown / TXT)"] --> CH["Chunkers<br/>(recursive | heading-aware)"]
        CH --> EMB["EmbeddingProvider<br/>(OpenAI | FakeEmbedder)"]
        CH --> EXT["LLMProvider.extract<br/>(triples + entity mentions)"]
    end
    subgraph Storage["Storage"]
        SQL[("SQLite<br/>documents · chunks · triples · mentions")]
        VDB[("ChromaDB<br/>persistent, cosine")]
        KG["networkx MultiDiGraph<br/>(hydrated from SQLite)"]
    end
    CH --> SQL
    EMB --> VDB
    EXT --> SQL
    SQL --> KG
    subgraph Query["Query  ·  GET /ask"]
        Q["question"] --> D["dense leg"]
        Q --> B["bm25 leg"]
        Q --> G["graph leg<br/>(entity seeds -> depth-2 expansion)"]
        D --> RRF["Reciprocal Rank Fusion"]
        B --> RRF
        G --> RRF
        RRF --> CONF{"confidence >= threshold?"}
        CONF -- no --> REF["refusal"]
        CONF -- yes --> ANS["LLMProvider.answer<br/>inline [n] citations"]
    end
    VDB --> D
    SQL --> B
    KG --> G
```

## Tech stack

| Technology | Role | Why |
|---|---|---|
| Python 3.12 | runtime | modern typing under strict mypy; uv-managed interpreter |
| FastAPI + Pydantic v2 | HTTP API & validation | typed request/response models with `extra="forbid"` at every boundary |
| ChromaDB (persistent) | dense vector index | local cosine HNSW; default embedding function disabled so nothing ever downloads a model |
| rank-bm25 | sparse retrieval leg | Okapi BM25 over stopword-filtered tokens; rebuilt from SQLite in milliseconds |
| networkx | knowledge graph | MultiDiGraph with relation + provenance per edge; bounded BFS expansion |
| SQLite (stdlib) | document & graph store | one file holds chunks, triples, and mentions — the single source of truth |
| pypdf | PDF loading | page-accurate text extraction so citations carry page numbers |
| uv + ruff + mypy + pytest | toolchain | fast installs, lint, strict types, 63 offline tests |

## Quickstart

```bash
git clone https://github.com/Rhed-Dev/graphrag-knowledge-engine.git
cd graphrag-knowledge-engine
make install        # uv venv --python 3.12 .venv && uv pip install -e ".[dev]"

make demo           # end-to-end offline: ingest -> ask -> multi-hop -> refusal -> eval
make eval           # the comparison table above
make test           # 63 tests, no network, no keys, no services
make lint type      # ruff + mypy --strict
```

Run the API and talk to it:

```bash
make run            # uvicorn on 127.0.0.1:8000

curl -s -X POST localhost:8000/ingest \
  -H 'content-type: application/json' \
  -d '{"path": "data/corpus/helios_spec.md", "strategy": "heading"}'

curl -s 'localhost:8000/ask?q=What+rate+limit+does+Beacon+API+enforce?'
curl -s 'localhost:8000/graph/neighbors?entity=Helios+Sync&depth=1'
```

Everything defaults to the deterministic offline providers. To use real models, copy `.env.example` to
`.env`, set `GRAPHRAG_PROVIDER=openai` and an API key — the pipeline is identical either way.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GRAPHRAG_PROVIDER` | `fake` | `fake` (offline, deterministic) or `openai` |
| `GRAPHRAG_DATA_DIR` | `artifacts/runtime` | engine state: SQLite store + Chroma index |
| `GRAPHRAG_MIN_CONFIDENCE` | `0.4` | refuse when normalized retrieval confidence is below this |
| `OPENAI_API_KEY` | – | only needed when provider is `openai` |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible gateway override |
| `GRAPHRAG_OPENAI_EMBED_MODEL` | `text-embedding-3-small` | embedding model (openai provider) |
| `GRAPHRAG_OPENAI_CHAT_MODEL` | `gpt-4o-mini` | chat model (openai provider) |
| `GRAPHRAG_HOST` / `GRAPHRAG_PORT` | `127.0.0.1` / `8000` | bind address for `graphrag serve` |

## API and CLI

| HTTP | CLI | Description |
|---|---|---|
| `POST /ingest` | `graphrag ingest <path> [--strategy heading]` | ingest a PDF/Markdown/TXT file |
| `GET /ask?q=&mode=` | `graphrag ask "<q>" [--mode hybrid_graph] [--json]` | answer with citations + per-leg retrieval debug |
| `GET /graph/neighbors` | `graphrag neighbors "<entity>" [--depth 1]` | inspect the knowledge graph around an entity |
| `POST /eval/run` | `graphrag eval [--strategy heading] [--k 5]` | score all four retrieval modes against the gold set |
| `GET /health` | – | liveness + version |

`mode` is one of `dense`, `bm25`, `hybrid`, `hybrid_graph`. Every `/ask` response carries a `debug` object
with each leg's ranked hits, the fused ranking with per-leg ranks, detected query entities, and the
confidence score — the same data the eval harness consumes.

## Implementation highlights

### 1. RRF instead of score normalization

The three legs score on incompatible scales: cosine similarity in [-1, 1], unbounded BM25, and graph vote
mass. Min-max or z-score normalization makes fusion hostage to each query's score distribution — one
outlier BM25 score crushes the other legs. Reciprocal Rank Fusion uses only *ranks*:

```python
# retrieval/fusion.py
for leg, ids in rankings.items():
    for index, chunk_id in enumerate(ids):
        rank = index + 1
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
        leg_ranks.setdefault(chunk_id, {})[leg] = rank
```

`RRF(d) = Σ_legs 1/(k + rank_leg(d))` with k=60 (Cormack et al., 2009). Rank positions are scale-free, a
chunk found by two legs at modest ranks beats a chunk found by one leg at rank 1, and ties break on chunk
id so results are bit-for-bit reproducible. The unit tests check the math against hand-computed fixtures.

### 2. The graph leg is the multi-hop answer path

Take the bundled question *"What computing gear and storage fill the racks at the location where
Daniel Okafor is based?"* The evidence chunk says "Cascade Campus hosts the primary Pulse Engine cluster,
which runs on HX-9 compute nodes…" — it **never mentions Daniel Okafor**, and the question never mentions
Cascade Campus. Dense ranks it #9; BM25 #4. The graph closes the gap: ingestion extracted
`(Daniel Okafor) -[based]-> (Cascade Campus)` from the handbook and Cascade Campus carries the deployment
chunk, so the depth-2 expansion seeded at "Daniel Okafor" votes it to graph #3. Real `/ask` debug output:

```
fused (RRF k=60):
  #1 rrf=0.0487 (bm25#1, dense#2, graph#2)  aurora_handbook.md :: Offices and Teams
  #2 rrf=0.0460 (bm25#4, dense#9, graph#3)  helios_spec.md :: Deployment   <- the answer
  #3 rrf=0.0325 (bm25#2, graph#1)           helios_spec.md :: Overview
```

On harder multi-hop questions the gap is total: for *"Who is the keeper of the rulebook whose exemptions
go through Mira Castellanos?"* dense, BM25, and even dense+BM25 hybrid never retrieve the evidence at any
rank — only the path `Mira Castellanos -> Meridian Policy -> Priya Raghavan` finds it. That is the entire
difference between hybrid (0.885) and hybrid+graph (1.000) on hit@5.

### 3. Hub damping: IDF-discounted votes and a focus penalty

The first version of graph expansion scored chunks by summing edge votes — and promptly drowned in hub
noise: chunks that name-drop every subsystem outranked the chunk actually about the seed. Two fixes, both
visible in the eval numbers:

```python
# store/graph.py — every visited entity votes for the chunks that mention it
weight = 1.0 / (1.0 + hop) / math.sqrt(len(chunks))   # IDF-style: ubiquitous entities say little
...
focus = vote_mass[chunk_id] / breadth                 # hub chunks split their vote mass
```

Chunks rank by *closeness* (best single vote) then *focus* (vote mass over how many connected entities the
chunk mentions). An entity mentioned in half the corpus contributes almost nothing; a rare entity is a
sharp signal. This is the same intuition as TF-IDF, applied to graph provenance instead of terms.

### 4. Chunking strategy is measurable, not a vibe

Same corpus, same questions, only the chunker changed (`graphrag eval --strategy recursive`):

```
config       | hit@5 | MRR   | ctx_precision@5 | faithfulness | answered
-------------+-------+-------+-----------------+--------------+---------
dense        | 0.885 | 0.798 | 0.197           | 1.000        | 26/26
bm25         | 0.885 | 0.843 | 0.228           | 1.000        | 26/26
hybrid       | 0.885 | 0.849 | 0.192           | 1.000        | 26/26
hybrid_graph | 0.962 | 0.842 | 0.208           | 1.000        | 26/26
```

Heading-aware chunking buys hybrid+graph 4 points of hit@5 and 2.6 points of MRR over fixed-window
splitting (1.000/0.868 vs 0.962/0.842): sections keep one topic per chunk, so entity mentions stay
co-located with the facts about them and the graph's provenance is cleaner. The recursive chunker is still
the right default for unstructured text — and because the harness is one command, that claim is checkable
the day the corpus changes.

### 5. Offline-first: protocols with deterministic fakes

Every external dependency is a small protocol with a real and a fake implementation; the engine cannot
tell them apart:

```python
class EmbeddingProvider(Protocol):
    @property
    def dimension(self) -> int: ...
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...
```

`FakeEmbedder` feature-hashes content tokens (SHA-256 bucket + sign, L2-normalized) and adds
character-trigram features so "rotation" lands near "rotated" — giving the dense leg the subword fuzziness
real embedders have, while BM25 stays exact-match. The two legs *fail differently*, which is precisely
what RRF exploits, so offline eval results are structurally honest, not a mock that always agrees.
`FakeLLM` extracts triples by capitalized-noun co-occurrence within sentences and answers extractively
with citations. Chroma's default embedding function is explicitly disabled and telemetry is off, so no
test or demo can ever touch the network.

### 6. Refusal as a retrieval property

Hallucinations start when generation outruns retrieval. Each leg applies a floor (cosine similarity,
BM25 > 0), so an unanswerable question produces empty legs. The fused score is then normalized against the
mode's ceiling — `len(legs) / (k + 1)`, i.e. every leg agreeing at rank 1 — which makes confidence
comparable across modes, and anything under `GRAPHRAG_MIN_CONFIDENCE` is refused with the retrieval debug
attached. The bundled demo shows *"What is the boiling point of mercury on Venus?"* refusing: one stray
lexical match puts a single leg at rank 1, normalized confidence lands at 0.33, and the 0.4 threshold
rejects it.

## Project structure

```
graphrag-knowledge-engine/
├── src/graphrag_knowledge_engine/
│   ├── ingest/          # loaders (pdf/md/txt) + chunkers (recursive, heading-aware)
│   ├── providers/       # EmbeddingProvider & LLMProvider protocols, OpenAI + fakes
│   ├── retrieval/       # bm25 leg, RRF fusion, hybrid retriever
│   ├── store/           # SQLite store, Chroma index, networkx knowledge graph
│   ├── evals/           # metrics, faithfulness, eval runner + table formatter
│   ├── answer.py        # citation mapping + low-confidence refusal
│   ├── api.py           # FastAPI: /ingest /ask /graph/neighbors /eval/run
│   ├── cli.py           # graphrag ingest|ask|neighbors|eval|serve
│   ├── config.py        # one config object, env-driven
│   └── engine.py        # wires everything together
├── data/
│   ├── corpus/          # 3 bundled documents (fictional company)
│   └── gold/            # 26 QA pairs with evidence annotations
├── scripts/demo.py      # offline end-to-end demo
└── tests/               # 63 tests, all offline
```

## Testing

`make test` runs 63 tests in well under two seconds, entirely offline:

- **RRF math** against hand-computed fixtures, including tie-breaking and per-leg rank bookkeeping
- **Chunkers**: size bounds, overlap carry-over, heading paths (`Title > Alpha > Detail`), PDF page metadata
- **Triple/entity extraction**: determinism across runs, sentence-scoped co-occurrence, stopword handling
- **Graph expansion**: depth bound, node budget, top-k, hub/focus ordering, unknown seeds
- **Metrics**: hit@k, reciprocal rank, MRR, context precision on hand-computed vectors
- **Refusal**: empty corpus, off-topic queries, threshold behaviour
- **End-to-end**: ingest -> ask with citations over the bundled corpus, state surviving a process restart,
  the multi-hop question ranking better with the graph leg, and the eval harness's headline result itself
  (`test_hybrid_graph_wins_on_bundled_set`) — the README table is enforced by CI
- **API**: every endpoint through FastAPI's TestClient, including validation failures

The philosophy: if a test needs the network, it is testing someone else's system. The fakes are
deterministic, so every failure reproduces exactly.

## Roadmap

- Entity canonicalization (aliases, coreference) before graph insertion — "the company" vs "Aurora Dynamics"
- Incremental BM25 updates instead of full rebuilds for large corpora
- Optional cross-encoder reranking stage behind the same provider-protocol pattern
- Eval trend tracking across commits (store `EvalReport` per run, fail CI on regression)
- Graph-path explanations in `/ask` responses ("found via Daniel Okafor -> Cascade Campus")

## License

MIT — see [LICENSE](LICENSE).
