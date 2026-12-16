
from langchain_chroma import Chroma

from vectorstore.embeddings import get_embedding_model


COLLECTION_NAME = "research_papers"
PERSIST_DIRECTORY = "chroma_db"


def create_vector_store(chunks, persist_directory=PERSIST_DIRECTORY):
    """Create a persistent Chroma store from document chunks."""

    embeddings = get_embedding_model()

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=COLLECTION_NAME,
    )


def load_vector_store(persist_directory=PERSIST_DIRECTORY):
    """Load an existing persistent Chroma store."""

    embeddings = get_embedding_model()

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )

