# Claude Mini-RAG

A tiny Python LLM project built with the **Anthropic Claude API**. It supports direct Q&A and an optional mini-RAG flow over a local `.txt` file. Every successful run prints a JSON object, making the output easy to reuse in another app or API.

## What it does

- Sends a question to Claude using the official Anthropic Python SDK.
- Returns structured JSON with `answer`, `sources`, and `mode`.
- Optionally reads a local text file, splits it into overlapping chunks, and retrieves relevant chunks with keyword matching.
- Sends the retrieved context to Claude so answers can be grounded in your own notes.
- Keeps API keys out of source control with `.env` and `.gitignore`.

> The retrieval step is intentionally lightweight (keyword overlap). It is a learning project, not a production-grade vector search system.

## Project structure

```text
claude-mini-rag/
├── app.py
├── knowledge.txt
├── tests/
│   └── test_retrieval.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 1. Requirements

- Python 3.10+
- An Anthropic API key from the [Claude Console](https://console.anthropic.com/)
- API access and available credits/billing for your account

## 2. Setup

```bash
# Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

Copy `.env.example` to `.env`, then add your own API key:

```env
ANTHROPIC_API_KEY=your_real_key_here
```

Never share your key or commit `.env` to GitHub.

## 3. Run direct Q&A

```bash
python app.py --question "Explain what an API is in two sentences."
```

Example output shape (the answer text will vary):

```json
{
  "answer": "An API is a way for software systems to communicate...",
  "sources": [],
  "mode": "direct"
}
```

## 4. Run mini-RAG over a text file

```bash
python app.py --question "How does the retrieval feature work?" --knowledge knowledge.txt
```

You can change the number of retrieved chunks:

```bash
python app.py --question "Where is the API key stored?" --knowledge knowledge.txt --top-k 2
```

Example output shape:

```json
{
  "answer": "The API key is loaded from an environment variable or a local .env file.",
  "sources": [1, 2],
  "mode": "mini-rag"
}
```

## 5. Run tests

The retrieval tests do not call the Claude API:

```bash
python -m unittest discover -s tests -v
```

## How it works

1. Parse the question and command-line options.
2. If a knowledge file is provided, split it into overlapping chunks.
3. Rank chunks by keyword overlap with the question.
4. Send the question and selected context to Claude.
5. Parse Claude's JSON response and print it to stdout.

## Limitations / next improvements

- Keyword retrieval is simple and can miss semantic matches.
- The model can still make mistakes; verify important answers.
- A future version could add embeddings, a vector database, citations with exact text spans, a FastAPI endpoint, and a small web UI.

## License

MIT
