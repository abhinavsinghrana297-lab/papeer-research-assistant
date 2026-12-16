
import os
from operator import itemgetter

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough,
)
from langchain_core.output_parsers import StrOutputParser

from vectorstore.store import load_vector_store


load_dotenv()


def format_documents(documents):

    formatted_chunks = []

    for document in documents:

        metadata = document.metadata

        page = metadata.get("page")

        if isinstance(page, int):
            location = f"PDF page {page + 1}"

        else:
            location = metadata.get(
                "title",
                metadata.get("content_type", "Document"),
            )

        source = metadata.get("source", "Unknown source")

        formatted_chunks.append(
            f"Source: {source}\n"
            f"Location: {location}\n"
            f"Content:\n{document.page_content}"
        )

    return "\n\n---\n\n".join(formatted_chunks)


def build_rag_chain(persist_directory="chroma_db"):
    """Build a RAG chain using Chroma retrieval and Groq generation."""

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from your .env file.")

    # 1. Load the existing vector database.
    vector_store = load_vector_store(
    persist_directory=persist_directory
    )

    # 2. Configure similarity retrieval.
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},
    )

    # 3. Configure the LLM.
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
    )

    # 4. Tell the model how to use the retrieved evidence.
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are Papeer, a research paper assistant.

Answer the user's question using only the supplied document context.

Rules:
- Base factual claims on the supplied context.
- Cite supporting passages using the available source information.
- For PDFs, cite PDF page numbers.
- For webpages, identify the webpage title or source.
- Do not invent page numbers or source locations.
- Do not invent source locations or citations.
- If the context does not contain enough evidence, say so clearly.
- Do not invent facts, theorem counts, quotations, or citations.
- Explain technical ideas clearly while preserving their meaning.

Document context:
{context}"""
        ),
        ("human", "{question}"),
    ])

    # 5. Build the LCEL pipeline.
    chain = (
        RunnablePassthrough.assign(
            context_docs=itemgetter("question") | retriever
        )
        .assign(
            context=(
                itemgetter("context_docs")
                | RunnableLambda(format_documents)
            )
        )
        .assign(
            answer=prompt | llm | StrOutputParser()
        )
    )

    return chain
