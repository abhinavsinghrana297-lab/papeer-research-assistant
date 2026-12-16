from pathlib import Path
from urllib.parse import urlparse
import tempfile

import requests
from bs4 import BeautifulSoup

from urllib.parse import urlparse, parse_qs
from langchain_core.documents import Document
from youtube_transcript_api import YouTubeTranscriptApi

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)


def _validate_file(file_path: str, extension: str) -> Path:
    """Validate the existence and extension of an input file."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() != extension:
        raise ValueError(f"Expected a {extension} file.")

    return path


def load_pdf(file_path: str) -> list:
    """Extract text from a PDF into page-level Documents."""

    path = _validate_file(file_path, ".pdf")

    documents = PyPDFLoader(str(path)).load()

    if not documents:
        raise ValueError("No pages could be extracted from the PDF.")

    return documents


def load_txt(file_path: str) -> list:
    """Extract text from a TXT file."""

    path = _validate_file(file_path, ".txt")

    documents = TextLoader(
        str(path),
        encoding="utf-8",
        autodetect_encoding=True,
    ).load()

    if not documents or not documents[0].page_content.strip():
        raise ValueError("No text could be extracted from the TXT file.")

    return documents


def load_markdown(file_path: str) -> list:
    """Extract content from a Markdown file."""

    path = _validate_file(file_path, ".md")

    documents = TextLoader(
        str(path),
        encoding="utf-8",
        autodetect_encoding=True,
    ).load()

    if not documents or not documents[0].page_content.strip():
        raise ValueError("No content could be extracted from Markdown.")

    return documents


def load_url(url: str) -> list:
    """Identify URL content type and extract it into Documents."""

    parsed_url = urlparse(url)

    if parsed_url.scheme not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are supported.")

    if not parsed_url.hostname:
        raise ValueError("Invalid URL.")

    if parsed_url.username or parsed_url.password:
        raise ValueError("URLs containing credentials are not supported.")

    response = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "Papeer/1.0"},
    )

    response.raise_for_status()

    content_type = (
        response.headers.get("Content-Type", "")
        .split(";")[0]
        .strip()
        .lower()
    )

    final_url = response.url
    path_suffix = Path(urlparse(final_url).path).suffix.lower()

    # --------------------------------------------------
    # 1. PDF URL
    # --------------------------------------------------

    if content_type == "application/pdf" or path_suffix == ".pdf":

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".pdf",
                delete=False,
            ) as temporary_file:

                temporary_file.write(response.content)
                temporary_path = temporary_file.name

            documents = load_pdf(temporary_path)

            for document in documents:
                document.metadata["source"] = final_url
                document.metadata["content_type"] = "pdf"

            return documents

        finally:
            if temporary_path:
                Path(temporary_path).unlink(missing_ok=True)

    # --------------------------------------------------
    # 2. TXT / Markdown URL
    # --------------------------------------------------

    if (
        content_type.startswith("text/plain")
        or content_type in ("text/markdown", "text/x-markdown")
        or path_suffix in (".txt", ".md")
    ):

        encoding = response.encoding or "utf-8"
        text = response.content.decode(encoding, errors="replace")

        if not text.strip():
            raise ValueError("No readable text found at this URL.")

        return [
            Document(
                page_content=text,
                metadata={
                    "source": final_url,
                    "content_type": "text",
                },
            )
        ]

    # --------------------------------------------------
    # 3. HTML webpage
    # --------------------------------------------------

    if content_type in (
        "text/html",
        "application/xhtml+xml",
    ):

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove unnecessary webpage elements.
        for element in soup(
            ["script", "style", "nav", "footer", "header"]
        ):
            element.decompose()

        title = (
            soup.title.get_text(strip=True)
            if soup.title
            else ""
        )

        text = soup.get_text(separator="\n", strip=True)

        if not text.strip():
            raise ValueError("No readable text found on this webpage.")

        return [
            Document(
                page_content=text,
                metadata={
                    "source": final_url,
                    "title": title,
                    "content_type": "html",
                },
            )
        ]

    raise ValueError(
        f"Unsupported URL content type: {content_type}"
    )


def load_youtube(url: str) -> list:
    """Extract a YouTube transcript into a LangChain Document."""

    parsed_url = urlparse(url)

    # Validate YouTube URL
    allowed_domains = {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
        "www.youtube-nocookie.com",
    }

    if parsed_url.hostname not in allowed_domains:
        raise ValueError("Invalid YouTube URL.")

    # Extract video ID
    if parsed_url.hostname == "youtu.be":
        video_id = parsed_url.path.strip("/")

    else:
        video_id = parse_qs(
            parsed_url.query
        ).get("v", [None])[0]

        if not video_id:
            parts = parsed_url.path.strip("/").split("/")

            if len(parts) == 2 and parts[0] in ("embed", "shorts"):
                video_id = parts[1]

    if not video_id or len(video_id) != 11:
        raise ValueError("Could not extract a valid YouTube video ID.")

    # Fetch transcript
    transcript = YouTubeTranscriptApi().fetch(
        video_id,
        languages=["en-US", "hi"],
        )

    # Preserve timestamps
    transcript_text = "\n".join(
        f"[{int(segment.start // 60):02d}:"
        f"{int(segment.start % 60):02d}] {segment.text}"
        for segment in transcript
    )

    if not transcript_text.strip():
        raise ValueError("No readable transcript found.")

    # Convert into LangChain Document
    document = Document(
        page_content=transcript_text,
        metadata={
            "source": url,
            "video_id": video_id,
            "content_type": "youtube",
            "language": transcript.language,
            "is_generated": transcript.is_generated,
        },
    )

    return [document]