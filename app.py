"""Step 4: the web page. Start it with: streamlit run app.py"""

import io

import anthropic
import streamlit as st
from pypdf.errors import PyPdfError

from answer import ask
from pdf_reader import read_pdf
from search import Embedder, Index


@st.cache_resource(show_spinner="Loading the search model (first time only)...")
def load_embedder():
    return Embedder()


@st.cache_resource(show_spinner="Reading the PDF...", max_entries=3)
def build_index(data: bytes, name: str):
    passages = read_pdf(io.BytesIO(data), name)
    return Index(passages, load_embedder()) if passages else None


def show_passages(passages):
    for number, p in enumerate(passages, start=1):
        with st.expander(f"[{number}] {p.source}, page {p.page}"):
            st.text(p.text)


def error_text(error: Exception) -> str:
    if isinstance(error, anthropic.AuthenticationError):
        return "Claude did not accept your sign-in or API key."
    if isinstance(error, anthropic.RateLimitError):
        return "Too many requests. Wait a minute and try again."
    if isinstance(error, anthropic.APIStatusError):
        return f"Claude returned an error: {error.message}"
    if isinstance(error, anthropic.APIConnectionError):
        return "Could not reach Claude. Check your internet connection."
    return "Claude is not set up yet. See 'Turn on written answers' in the README."


st.title("Ask your PDF")
st.caption("Finds the right pages in a PDF and answers with page numbers.")

upload = st.file_uploader("Choose a PDF", type="pdf")
use_claude = st.toggle(
    "Write an answer with Claude",
    help="Sends your question and the matching passages to Claude. This costs money. "
    "When off, the search runs only on this computer.",
)

if upload:
    try:
        index = build_index(upload.getvalue(), upload.name)
    except PyPdfError:
        st.error("This file could not be read. It may be damaged or password protected.")
        st.stop()
    if index is None:
        st.warning("No text found. This may be a scanned PDF, which needs OCR first.")
        st.stop()

    question = st.text_input("Your question")
    if question.strip():
        passages = [p for p, _ in index.search(question)]
        if use_claude:
            try:
                with st.spinner("Writing the answer..."):
                    result = ask(question, passages)
            except (anthropic.AnthropicError, TypeError) as error:
                st.error(error_text(error))
            else:
                st.markdown(result.text)
                if result.sources:
                    st.subheader("Sources")
                    show_passages(result.sources)
                st.stop()
        st.subheader("Closest passages")
        show_passages(passages)
