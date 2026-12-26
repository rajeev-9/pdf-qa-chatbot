# Ask your PDF

A small web app that answers questions about a PDF and shows which pages the
answer came from. It uses retrieval-augmented generation (RAG): first find the
right passages, then let an AI model answer from those passages only.

## How it works

1. **Read** (`pdf_reader.py`): takes the text from each page and cuts it into
   passages of 180 words. Neighbouring passages share 40 words, so a sentence
   cut in one is still whole in the next.
2. **Search** (`search.py`): turns every passage into a vector with a small
   embedding model that runs on your computer. The question becomes a vector
   too, and cosine similarity finds the 4 closest passages.
3. **Answer** (`answer.py`): sends the question and those 4 passages to Claude,
   which must answer from them and cite them. Each citation leads to a page.
4. **Show** (`app.py`): a Streamlit page to upload a PDF and ask questions.

## Run it

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the embedding model. After that, search works without
an account or a key, and your PDF stays on your computer.

## Turn on written answers

Written answers use the Claude API, which costs money. Sign in, then switch on
"Write an answer with Claude" in the app:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Your question and the 4 passages are then sent to Claude. Set `CLAUDE_MODEL` to
use a different Claude model. Never put a key in the code or on GitHub.

## Run the tests

```bash
python -m unittest discover tests
```

The tests need no internet, account or key.

## Limits

- Scanned PDFs have no text, so they need OCR first.
- Tables and columns can come out in the wrong order.
- The search always returns 4 passages, even when none of them fit.
- Each question stands alone. The app does not remember earlier ones.
- Vectors are kept in memory, which is fine for one PDF. Many large PDFs would
  need a vector database.
