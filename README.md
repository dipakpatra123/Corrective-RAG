# Corrective RAG (CRAG) with LangGraph

A step-by-step implementation of **Corrective Retrieval-Augmented Generation (CRAG)** using LangChain, LangGraph, FAISS, OpenAI and Tavily web search. The project is organised as six notebooks that start from a basic RAG pipeline and add one idea at a time until you reach the full corrective pipeline.

The sample knowledge base is a machine learning textbook in PDF form, but any PDF will work.

## Why Corrective RAG?

A basic RAG system assumes that whatever the retriever returns is useful. When retrieval is poor (the book does not cover the topic, or the chunks are only loosely related), the LLM either hallucinates or answers from noisy context.

CRAG adds a quality check after retrieval:

1. **Grade** every retrieved chunk for relevance to the question.
2. **Decide** whether retrieval was *correct*, *incorrect* or *ambiguous*.
3. **Correct** the course: use the documents, fall back to web search, or combine both.
4. **Refine** the evidence sentence by sentence so the LLM only sees what helps.

## Final pipeline

```mermaid
flowchart TD
    A[User question] --> B[Retrieve top-k chunks from FAISS]
    B --> C[Evaluate each chunk: score 0.0 to 1.0]
    C -->|any score > 0.7: CORRECT| F[Refine internal docs]
    C -->|all scores < 0.3: INCORRECT| D[Rewrite query for web search]
    C -->|otherwise: AMBIGUOUS| D
    D --> E[Tavily web search]
    E --> F2[Refine: web docs only, or internal + web docs]
    F --> G[Generate answer from refined context]
    F2 --> G
    G --> H[Final answer]
```

| Verdict | Condition | Evidence used |
|---|---|---|
| CORRECT | At least one chunk scores above `UPPER_TH` (0.7) | Internal documents only |
| INCORRECT | Every chunk scores below `LOWER_TH` (0.3) | Web results only |
| AMBIGUOUS | Anything in between | Internal documents plus web results |

**Knowledge refinement** (decompose, filter, recompose): the selected documents are split into sentences, an LLM judge keeps only the sentences that directly help answer the question, and the kept sentences are joined into the final context.

## Notebooks

Each notebook is self-contained and adds one feature to the previous one.

| # | Notebook | What it adds |
|---|---|---|
| 1 | `1_basic_rag.ipynb` | Baseline RAG: load PDF, chunk, embed, store in FAISS, retrieve, generate. Built as a two-node LangGraph. |
| 2 | `2_retrieval_refinement.ipynb` | Sentence-level refinement: decompose retrieved text, filter with an LLM judge, recompose. |
| 3 | `3_retrieval_evaluator.ipynb` | LLM retrieval evaluator with two thresholds and conditional routing (CORRECT / INCORRECT / AMBIGUOUS). |
| 4 | `4_web_search_refinement.ipynb` | Tavily web search for the INCORRECT path, refined with the same sentence-level filter. |
| 5 | `5_query_rewrite.ipynb` | Rewrites the question into a keyword search query before searching the web. |
| 6 | `final_CRAG.ipynb` | Complete pipeline, including the AMBIGUOUS path that combines internal and web evidence. |

Commented versions of each notebook (with an explanation of every step) are available as `*_commented.ipynb`.

## Tech stack

- **Orchestration:** LangGraph (`StateGraph`, conditional edges)
- **LLM framework:** LangChain
- **Models:** OpenAI `gpt-4o-mini` (grading, filtering, rewriting, answering), `gpt-4o` in the basic notebook, `text-embedding-3-large` for embeddings
- **Vector store:** FAISS (local, in memory)
- **Web search:** Tavily
- **PDF loading:** `pypdf` via `PyPDFLoader`
- **Structured outputs:** Pydantic with `llm.with_structured_output(...)`

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/dipakpatra123/Corrective-RAG.git
cd Corrective-RAG
```

### 2. Create an environment

Python 3.11 or 3.12 is recommended. Very new Python versions can have package compatibility problems (for example with `faiss-cpu`).

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

Or with conda:

```bash
conda create -n crag python=3.12
conda activate crag
```

### 3. Install dependencies

```bash
pip install -U langchain langchain-community langchain-openai langchain-text-splitters \
  langchain-core langgraph faiss-cpu pypdf python-dotenv pydantic ipykernel jupyter
```

### 4. Add your API keys

Create a `.env` file in the project root (a template is shown below). **Never commit this file.**

```
OPENAI_API_KEY=your-openai-key
TAVILY_API_KEY=your-tavily-key
```

`TAVILY_API_KEY` is only needed for notebooks 4, 5 and the final notebook. You can get a key from [tavily.com](https://tavily.com).

Make sure `.env` is listed in `.gitignore`:

```
.env
vector_store/
.venv/
__pycache__/
```

### 5. Add a PDF

The notebooks read the document from `./data/ML Book.pdf`. Create a `data` folder and place your own PDF there, or change the path in the loading cell:

```python
docs = PyPDFLoader("./data/your-file.pdf").load()
```

### 6. Run the notebooks

```bash
jupyter notebook
```

Open the notebooks in order, starting with `1_basic_rag.ipynb`. Run the cells from top to bottom.

> Embedding the whole PDF calls the OpenAI API for every chunk, so the first run of each notebook costs a small amount of tokens. The basic notebook saves the index to `vector_store/` so you can reload it instead of re-embedding.

## Project structure

```
Corrective-RAG/
├── data/
│   └── ML Book.pdf                  # your PDF (not included in the repo)
├── 1_basic_rag.ipynb
├── 2_retrieval_refinement.ipynb
├── 3_retrieval_evaluator.ipynb
├── 4_web_search_refinement.ipynb
├── 5_query_rewrite.ipynb
├── final_CRAG.ipynb
├── .env                             # secrets (never committed)
├── .gitignore
└── README.md
```

## How it works

### Shared graph state

All notebooks pass a typed dictionary between nodes:

| Field | Purpose |
|---|---|
| `question` | The user's question |
| `docs` | Chunks returned by the retriever |
| `good_docs` | Chunks scoring above `LOWER_TH` |
| `verdict`, `reason` | Evaluator outcome and explanation |
| `strips`, `kept_strips` | All sentences, and the sentences that passed the filter |
| `refined_context` | Final context given to the LLM |
| `web_query`, `web_docs` | Rewritten search query and web results |
| `answer` | The final answer |

### Main nodes

- **`retrieve_node`**: fetches the top 4 similar chunks from FAISS.
- **`eval_each_doc_node`**: scores each chunk from 0.0 to 1.0 with a strict LLM judge and sets the verdict.
- **`rewrite_query_node`**: converts the question into a short keyword query (6 to 14 words), adding a recency constraint when the question implies it.
- **`web_search_node`**: runs Tavily and wraps each result as a LangChain `Document`.
- **`refine`**: decomposes, filters and recomposes the evidence based on the verdict.
- **`generate`**: answers using only the refined context and says it doesn't know when the context is insufficient.

### Configuration you can tune

| Setting | Default | Effect |
|---|---|---|
| `chunk_size` / `chunk_overlap` | 900 / 150 | Granularity of retrieved chunks |
| `k` | 4 | Number of chunks retrieved |
| `UPPER_TH` | 0.7 | Score needed for a CORRECT verdict |
| `LOWER_TH` | 0.3 | Score below which a chunk is considered irrelevant |
| Sentence length filter | 20 characters | Drops fragments during decomposition |
| `max_results` (Tavily) | 5 | Number of web results |

## Example questions to try

- *Internal knowledge (expected CORRECT):* "Explain the bias-variance tradeoff"
- *Not in the book (expected INCORRECT):* "Recent AI news"
- *Mixed coverage (may be AMBIGUOUS):* "Batch normalization vs layer normalization"

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'langchain_community'` | Install the packages in the same environment your notebook kernel uses, then restart the kernel. |
| `ImportError: pypdf package not found` | `pip install pypdf` |
| `UnicodeEncodeError` during embedding | Already handled: each chunk is cleaned with `.encode("utf-8", "ignore").decode("utf-8", "ignore")`. |
| `IndexError` when printing `docs[3]` | The retriever returns `k` chunks. With `k=3`, only indexes 0 to 2 exist. |
| `RuntimeError: asyncio.run() cannot be called from a running event loop` | Notebooks already run an event loop. Use `await`, or run `nest_asyncio.apply()` in notebooks only. |
| GitHub push blocked for secrets | Remove `.env` from the commit history, add it to `.gitignore`, and rotate the exposed key. |
| Tavily errors | Check that `TAVILY_API_KEY` is set in `.env` and that `load_dotenv()` ran. |

## Limitations and ideas for improvement

- Sentence-level filtering makes one LLM call per sentence, which is slow and costly. Batch the sentences or use a lighter model.
- The simple regex sentence splitter can break on abbreviations such as "Fig." or "et al.". A tokenizer such as NLTK or spaCy would be more accurate.
- Grading each chunk separately adds latency. Run the evaluations in parallel.
- The evaluator thresholds are hand-picked. Tune them on a labelled set of questions.
- Add citations that link each statement to a source page or URL.
- Add an automated evaluation (retrieval relevance, groundedness, answer accuracy) to compare each notebook's improvements.
- Wrap the final graph in a FastAPI service, and add a persistent checkpointer for multi-turn conversations.

## Reference

This project follows the ideas in *Corrective Retrieval Augmented Generation* (https://arxiv.org/pdf/2401.15884), which proposes a lightweight retrieval evaluator, web search as a fallback, and a decompose-then-recompose strategy to filter retrieved knowledge.

## License

Add a license of your choice (for example MIT) before sharing the repository publicly, and make sure you have the right to share any PDF you use.
