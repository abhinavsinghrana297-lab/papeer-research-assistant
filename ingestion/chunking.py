from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):
    """Split documents using a token-based size estimate."""

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=400,
        chunk_overlap=60,
        add_start_index=True,
    )

    return splitter.split_documents(documents)
