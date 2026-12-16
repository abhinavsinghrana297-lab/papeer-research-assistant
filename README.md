# Papeer – Research Paper Assistant 
https://papeer-research-assistant.streamlit.app/

Papeer is a Retrieval-Augmented Generation (RAG) based AI assistant that helps users understand research papers and other sources of information.

Users can upload documents, provide webpage URLs, or enter YouTube video links and ask questions about their content. Papeer retrieves relevant information and uses an LLM to generate context-based answers with supporting sources.

## Features

- **Multiple Input Formats:** Upload PDF, TXT and Markdown files.
- **URL Ingestion:** Extract content from webpages and directly accessible online documents.
- **YouTube Integration:** Retrieve available video transcripts and ask questions about them.
- **Semantic Search:** Retrieve relevant document chunks using vector embeddings.
- **Context-Based Answers:** Generate answers using retrieved information rather than relying entirely on the LLM's internal knowledge.
- **Source References:** View the retrieved document excerpts supporting each answer.
- **Persistent Vector Storage:** Store and reuse previously created document indexes.

## Tech Stack

- Python
- Streamlit
- LangChain
- Groq API
- HuggingFace Sentence Transformers
- ChromaDB
- YouTube Transcript API

## Project Structure

```text
papeer-research-assistant/
│
├── ingestion/
│   ├── __init__.py
│   ├── loaders.py
│   └── chunking.py
│
├── vectorstore/
│   └── store.py
│
├── app.py
├── rag_chain.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/abhinavsinghrana297-lab/papeer-research-assistant.git
```

Navigate to the project directory:

```bash
cd papeer-research-assistant
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root directory and add your Groq API key:

```env
GROQ_API_KEY=your_api_key_here
```

Make sure not to upload your API key to GitHub.

## Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit in your browser.

## Future Improvements

- Improve retrieval accuracy and document understanding.
- Support additional research and information sources.
- Optimize chunking and retrieval strategies.
- Improve handling of complex queries and structured information.
- Introduce user-level session management and temporary vector storage.

---

**Papeer** – Making research papers easier to understand.
