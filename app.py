import hashlib
import tempfile
from pathlib import Path

import streamlit as st

from ingestion.loaders import (
    load_pdf,
    load_txt,
    load_markdown,
    load_url,
    load_youtube,
)
from ingestion.chunking import split_documents
from vectorstore.store import create_vector_store
from rag_chain import build_rag_chain


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Papeer | Research Paper Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Papeer")
st.caption("Your AI assistant for understanding research papers.")


# --------------------------------------------------
# 2. Session state
# --------------------------------------------------

if "active_source_hash" not in st.session_state:
    st.session_state.active_source_hash = None

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# 3. Select input method
# --------------------------------------------------

st.subheader("Add your source")

input_method = st.radio(
    "Select input method",
    ["Upload File", "Enter URL", "YouTube Video"],
    horizontal=True,
)

source_hash = None
source_label = None
file_bytes = None
file_extension = None


# --------------------------------------------------
# 4. File input
# --------------------------------------------------

if input_method == "Upload File":

    uploaded_file = st.file_uploader(
        "Upload your document",
        type=["pdf", "txt", "md"],
        help="Supported formats: PDF, TXT and Markdown.",
    )

    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()
        file_extension = Path(uploaded_file.name).suffix.lower()

        # Preserve the existing file-hash format so old indexes
        # can still be reused.
        source_hash = hashlib.sha256(
            file_extension.encode() + file_bytes
        ).hexdigest()

        source_label = uploaded_file.name
        st.caption(f"Selected file: {source_label}")


# --------------------------------------------------
# 5. Web URL input
# --------------------------------------------------

elif input_method == "Enter URL":

    url = st.text_input(
        "Enter webpage or document URL",
        placeholder="https://example.com/research-paper.pdf",
    )

    if url.strip():

        source_label = url.strip()

        # Preserve the existing URL-hash format.
        source_hash = hashlib.sha256(
            source_label.encode()
        ).hexdigest()


# --------------------------------------------------
# 6. YouTube input
# --------------------------------------------------

else:

    youtube_url = st.text_input(
        "Enter YouTube video URL",
        placeholder="https://www.youtube.com/watch?v=...",
        help="Papeer will retrieve the video's available transcript.",
    )

    if youtube_url.strip():

        source_label = youtube_url.strip()

        # Use a prefix to keep YouTube indexes separate from webpage indexes.
        source_hash = hashlib.sha256(
            f"youtube:{source_label}".encode()
        ).hexdigest()


# --------------------------------------------------
# 7. Source processing
# --------------------------------------------------

if source_hash is not None:

    database_dir = Path("chroma_db") / source_hash

    source_is_ready = (
        st.session_state.active_source_hash == source_hash
        and st.session_state.rag_chain is not None
    )

    if source_is_ready:
        st.success("Source is ready. You can ask questions below.")

    if st.button(
        "Process source",
        type="primary",
        disabled=source_is_ready,
    ):

        temporary_path = None

        try:

            database_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            index_marker = database_dir / ".indexed"

            # Reuse an existing vector database.
            if index_marker.is_file():

                st.info("Existing index found. Reusing it.")

            else:

                # --------------------------------------
                # Load source
                # --------------------------------------

                with st.spinner("Extracting content..."):

                    if input_method == "Upload File":

                        with tempfile.NamedTemporaryFile(
                            suffix=file_extension,
                            delete=False,
                        ) as temporary_file:

                            temporary_file.write(file_bytes)
                            temporary_path = temporary_file.name

                        if file_extension == ".pdf":
                            documents = load_pdf(temporary_path)

                        elif file_extension == ".txt":
                            documents = load_txt(temporary_path)

                        elif file_extension == ".md":
                            documents = load_markdown(temporary_path)

                        else:
                            raise ValueError("Unsupported file format.")

                        for document in documents:
                            document.metadata["source"] = source_label

                    elif input_method == "Enter URL":

                        documents = load_url(source_label)

                    else:

                        documents = load_youtube(source_label)

                        for document in documents:
                            document.metadata["source"] = source_label

                if not documents:
                    raise ValueError("No content was extracted.")

                if not any(
                    document.page_content.strip()
                    for document in documents
                ):
                    raise ValueError("The source contains no readable text.")

                # --------------------------------------
                # Chunking
                # --------------------------------------

                with st.spinner("Splitting content into chunks..."):

                    chunks = split_documents(documents)

                if not chunks:
                    raise ValueError("No chunks were generated.")

                # --------------------------------------
                # Vector store
                # --------------------------------------

                with st.spinner("Building searchable index..."):

                    create_vector_store(
                        chunks,
                        persist_directory=str(database_dir),
                    )

                index_marker.write_text(
                    "Index created successfully.",
                    encoding="utf-8",
                )

                st.success(
                    f"Indexed {len(chunks)} chunks successfully."
                )

            # ------------------------------------------
            # Build RAG chain
            # ------------------------------------------

            chain = build_rag_chain(
                persist_directory=str(database_dir)
            )

            st.session_state.rag_chain = chain
            st.session_state.active_source_hash = source_hash
            st.session_state.messages = []

            st.success("Papeer is ready to answer your questions!")

        except Exception as error:

            st.error(f"Could not process source: {error}")

        finally:

            if temporary_path is not None:
                Path(temporary_path).unlink(missing_ok=True)


# --------------------------------------------------
# 8. Chat history
# --------------------------------------------------

st.divider()
st.subheader("Ask your source")

active_chain = None

if (
    source_hash is not None
    and st.session_state.active_source_hash == source_hash
):
    active_chain = st.session_state.rag_chain


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander(
                    f"View retrieved sources ({len(sources)})"
                ):

                    for index, source in enumerate(sources, start=1):

                        st.markdown(
                            f"**Source {index} — {source['location']}**"
                        )

                        st.caption(source["filename"])
                        st.write(source["text"][:1500])
                        st.divider()


# --------------------------------------------------
# 9. Question answering
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about your document, webpage or video..."
)

if question:

    if active_chain is None:

        st.warning(
            "Add a source and click 'Process source' first."
        )

    else:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        try:

            with st.spinner(
                "Searching your source and generating an answer..."
            ):

                result = active_chain.invoke(
                    {"question": question}
                )

            answer = result["answer"]
            sources = []

            for document in result["context_docs"]:

                metadata = document.metadata
                page = metadata.get("page")
                content_type = metadata.get("content_type")

                if isinstance(page, int):
                    location = f"PDF page {page + 1}"

                elif content_type == "youtube":
                    location = "YouTube transcript"

                else:
                    location = metadata.get(
                        "title",
                        content_type or "Webpage / Document",
                    )

                sources.append(
                    {
                        "filename": metadata.get(
                            "source",
                            source_label,
                        ),
                        "location": location,
                        "text": document.page_content,
                    }
                )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                }
            )

            with st.chat_message("assistant"):

                st.markdown(answer)

                if sources:

                    with st.expander(
                        f"View retrieved sources ({len(sources)})"
                    ):

                        for index, source in enumerate(sources, start=1):

                            st.markdown(
                                f"**Source {index} — {source['location']}**"
                            )

                            st.caption(source["filename"])
                            st.write(source["text"][:1500])
                            st.divider()

        except Exception as error:

            st.error(
                f"Could not generate an answer: {error}"
            )
