
import streamlit as st
import pypdf
import faiss
import numpy as np
import hashlib

from io import BytesIO
from sentence_transformers import SentenceTransformer
from groq import Groq

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="PDF AI Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF AI Assistant")
st.caption(
    "Upload a PDF, ask questions, and get answers "
    "grounded strictly in your document."
)

# =========================================================
# 2. CONSTANTS
# =========================================================

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.1-8b-instant"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4

# =========================================================
# 3. SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "active_doc_id" not in st.session_state:
    st.session_state.active_doc_id = None

# =========================================================
# 4. LOAD API KEY
# =========================================================

def get_groq_api_key():

    """
    First check Streamlit secrets.
    If no secret exists, use the sidebar input.
    """

    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_key = ""

    if secret_key:
        return secret_key

    return st.session_state.get("manual_groq_key", "")

# =========================================================
# 5. SIDEBAR
# =========================================================

with st.sidebar:

    st.header("⚙️ Settings")

    uploaded_file = st.file_uploader(
        "Upload your PDF document",
        type=["pdf"],
        help="Upload a text-based PDF document."
    )

    st.divider()

    st.subheader("🔑 Groq API Key")

    # The password field is a fallback.
    # Streamlit secrets always take priority.

    try:
        saved_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        saved_key = ""

    if saved_key:
        st.success("Using API key from Streamlit Secrets.")
    else:
        st.info("Enter your Groq API key below.")

    manual_key = st.text_input(
        "GROQ_API_KEY",
        type="password",
        placeholder="Enter your Groq API key",
        disabled=bool(saved_key)
    )

    st.session_state.manual_groq_key = manual_key

    st.divider()

    st.caption(
        "Powered by FAISS, Sentence Transformers "
        "and Groq Llama."
    )

# =========================================================
# 6. LOAD EMBEDDING MODEL
# =========================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():

    """
    Load the embedding model only once.
    Cached across Streamlit reruns.
    """

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )

    return model

# =========================================================
# 7. EXTRACT PDF TEXT PAGE BY PAGE
# =========================================================

def extract_pdf_text(pdf_bytes):

    """
    Extract text from each PDF page.

    Empty or scanned pages are skipped.
    Each extracted page retains its page number.
    """

    reader = pypdf.PdfReader(
        BytesIO(pdf_bytes)
    )

    pages = []

    skipped_pages = 0

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        try:
            text = page.extract_text() or ""

            text = text.strip()

            if text:
                pages.append(
                    (page_number, text)
                )
            else:
                skipped_pages += 1

        except Exception:
            skipped_pages += 1

    return pages, skipped_pages

# =========================================================
# 8. SPLIT TEXT INTO OVERLAPPING CHUNKS
# =========================================================

def create_chunks(pages):

    """
    Split extracted text into chunks.

    Chunk size: 800 characters.
    Overlap: 100 characters.

    Every chunk contains its original page number.
    """

    chunks = []

    for page_number, page_text in pages:

        start = 0

        while start < len(page_text):

            end = min(
                start + CHUNK_SIZE,
                len(page_text)
            )

            chunk_text = page_text[start:end]

            # Attach page citation to every chunk.
            formatted_chunk = (
                f"[Page {page_number}] "
                f"{chunk_text}"
            )

            chunks.append(formatted_chunk)

            if end == len(page_text):
                break

            # Move forward while retaining overlap.
            start = end - CHUNK_OVERLAP

    return chunks

# =========================================================
# 9. BUILD FAISS VECTOR INDEX
# =========================================================

@st.cache_resource(
    show_spinner="Reading PDF and building FAISS index..."
)
def build_faiss_index(pdf_bytes, file_name):

    """
    Build and cache the FAISS index.

    Cache identity depends on:
    - PDF file bytes
    - PDF file name

    Uploading another PDF creates a new cached index.
    Asking more questions reuses the existing index.
    """

    # Extract PDF content.
    pages, skipped_pages = extract_pdf_text(
        pdf_bytes
    )

    if not pages:
        raise ValueError(
            "No readable text was found in this PDF. "
            "It may contain only scanned images."
        )

    # Split extracted text.
    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError(
            "No text chunks could be created."
        )

    # Load cached embedding model.
    model = load_embedding_model()

    # Convert chunks into numerical vectors.
    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    # Create FAISS index using inner product.
    # Normalized vectors make this equivalent
    # to cosine similarity.

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(
        dimension
    )

    # Store vectors in the index.
    index.add(embeddings)

    return index, chunks, skipped_pages, len(pages)

# =========================================================
# 10. RETRIEVE RELEVANT CHUNKS
# =========================================================

def retrieve_chunks(question, index, chunks, model):

    """
    Convert the question into an embedding.
    Search FAISS for the most relevant chunks.
    Return the top 4 results.
    """

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype=np.float32
    )

    # Retrieve up to four chunks.
    k = min(TOP_K, index.ntotal)

    scores, indices = index.search(
        question_embedding,
        k
    )

    retrieved_chunks = []

    for idx in indices[0]:

        if idx < 0:
            continue

        retrieved_chunks.append(
            chunks[idx]
        )

    return retrieved_chunks

# =========================================================
# 11. GROQ ANSWER GENERATOR
# =========================================================

def generate_answer(question, retrieved_chunks, api_key):

    """
    Send retrieved document context and the
    user's question to Groq.

    The model must answer using retrieved context only.
    """

    client = Groq(
        api_key=api_key
    )

    context = "\n\n".join(
        retrieved_chunks
    )

    system_prompt = """
You are a strict PDF question-answering assistant.

Your task is to answer questions using ONLY
the retrieved context supplied by the user.

STRICT RULES:

1. Use only information present in the retrieved context.
2. Never use outside knowledge or assumptions.
3. Do not invent facts, figures, dates or explanations.
4. Cite the relevant page number using [Page X].
5. If information comes from multiple pages,
   cite all relevant pages.
6. If the answer is not available in the context,
   respond with exactly:

   I could not find this information in the uploaded document.

7. If the question contains multiple parts, answer
   only the parts supported by the context.

8. Keep answers clear, helpful and easy to understand.

Remember: Accuracy is more important than completeness.
"""

    user_prompt = f"""
RETRIEVED DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

Answer strictly using the retrieved context.
Include page citations.
"""

    response = client.chat.completions.create(

        model=GROQ_MODEL,

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        temperature=0.1,

        max_tokens=1024
    )

    return response.choices[0].message.content

# =========================================================
# 12. PROCESS UPLOADED PDF
# =========================================================

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    # Create a unique identity for the document.
    doc_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    doc_id = f"{uploaded_file.name}_{doc_hash}"

    # Reset chat when a different document is uploaded.
    if st.session_state.active_doc_id != doc_id:

        st.session_state.messages = []

        st.session_state.active_doc_id = doc_id

    try:

        # Build or reuse the cached index.
        index, chunks, skipped_pages, total_pages = (
            build_faiss_index(
                pdf_bytes,
                uploaded_file.name
            )
        )

        st.success(
            f"Document ready: {uploaded_file.name}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total PDF pages",
            total_pages
        )

        col2.metric(
            "Text chunks",
            len(chunks)
        )

        col3.metric(
            "Skipped pages",
            skipped_pages
        )

        st.divider()

        # Load the cached model for retrieval.
        embedding_model = load_embedding_model()

        # -----------------------------------------
        # DISPLAY PREVIOUS CHAT MESSAGES
        # -----------------------------------------

        for message in st.session_state.messages:

            with st.chat_message(
                message["role"]
            ):

                st.markdown(
                    message["content"]
                )

                # Show retrieved chunks below
                # every assistant response.

                if message["role"] == "assistant":

                    with st.expander(
                        "🔍 View Retrieved RAG Chunks"
                    ):

                        if message["chunks"]:

                            for i, chunk in enumerate(
                                message["chunks"],
                                start=1
                            ):

                                st.markdown(
                                    f"**Chunk {i}**"
                                )

                                st.text(chunk)

                                if i < len(message["chunks"]):
                                    st.divider()

                        else:

                            st.info(
                                "No chunks were retrieved."
                            )

        # -----------------------------------------
        # CHAT INPUT
        # -----------------------------------------

        question = st.chat_input(
            "Ask anything about your PDF..."
        )

        if question:

            # Display user question.
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": question
                }
            )

            with st.chat_message("user"):
                st.markdown(question)

            api_key = get_groq_api_key()

            if not api_key:

                answer = (
                    "Please enter your Groq API key "
                    "in the sidebar to start asking questions."
                )

                retrieved_chunks = []

            else:

                try:

                    with st.spinner(
                        "Searching document and generating answer..."
                    ):

                        # Retrieve relevant context.
                        retrieved_chunks = retrieve_chunks(
                            question,
                            index,
                            chunks,
                            embedding_model
                        )

                        # Generate grounded answer.
                        answer = generate_answer(
                            question,
                            retrieved_chunks,
                            api_key
                        )

                except Exception as e:

                    answer = (
                        f"An error occurred: {str(e)}"
                    )

                    retrieved_chunks = []

            # Save assistant response and retrieved chunks.
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "chunks": retrieved_chunks
                }
            )

            # Display assistant response immediately.
            with st.chat_message("assistant"):

                st.markdown(answer)

                with st.expander(
                    "🔍 View Retrieved RAG Chunks"
                ):

                    if retrieved_chunks:

                        for i, chunk in enumerate(
                            retrieved_chunks,
                            start=1
                        ):

                            st.markdown(
                                f"**Chunk {i}**"
                            )

                            st.text(chunk)

                            if i < len(retrieved_chunks):
                                st.divider()

                    else:

                        st.info(
                            "No chunks were retrieved."
                        )

    except Exception as e:

        st.error(
            f"Could not process this PDF: {str(e)}"
        )

else:

    st.info(
        "👈 Upload a PDF document from the sidebar "
        "to get started."
    )

    st.markdown(
        """
        ### What can this application do?

        - 📄 Read PDF documents.
        - 🧠 Convert document text into embeddings.
        - 🔎 Retrieve the four most relevant chunks.
        - 💬 Answer questions using Groq AI.
        - 📍 Include page citations in answers.
        - 🔍 Display retrieved chunks for learning.

        **Important:** Scanned/image-only pages are skipped.
        OCR is not included in this version.
        """
    )
