from pathlib import Path
import hashlib
import re

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION = "university_knowledge"

DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_vectorstore():
    embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")

    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH)
    )


def ingest_pdf(uploaded_file):
    """Save and index a PDF uploaded through Streamlit."""

    pdf_bytes = uploaded_file.getvalue()

    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    filename = Path(uploaded_file.name).name
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)

    saved_name = f"{file_hash[:12]}_{filename}"
    pdf_path = DATA_DIR / saved_name

    vectorstore = get_vectorstore()

    existing = vectorstore.get(
        where={"file_hash": file_hash},
        limit=1
    )

    if existing["ids"]:
        return f"Already indexed: {filename}"

    pdf_path.write_bytes(pdf_bytes)

    try:
        loader = PyMuPDFLoader(str(pdf_path))
        documents = loader.load()

        # Fix unlabeled / mislabeled year tables (handbook layout)
        for d in documents:
            t = d.page_content
            # "YEAR 01 / YEAR 02" heading really belongs to the Year 02 table
            t = re.sub(r"YEAR 01\s*\n\s*YEAR 02", "YEAR 02", t)
            # The table starting with CS101.3 is Year 01 but has no label
            t = re.sub(
                r"(Module Code\s*\n\s*Module Name\s*\n\s*Credit\s*\n\s*Value\s*\n\s*Type\s*\n\s*CS101\.3)",
                r"YEAR 01\n\1",
                t
            )
            d.page_content = t

        # Split each page at every "YEAR 0x" heading (one table per piece)
        year_docs = []
        for d in documents:
            parts = re.split(r"(?=YEAR 0\d)", d.page_content)
            for p in parts:
                if p.strip():
                    year_docs.append(
                        Document(page_content=p, metadata=dict(d.metadata))
                    )
        documents = year_docs

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        chunks = splitter.split_documents(documents)

        # Work out which programme each page belongs to
        programme_by_page = {}
        current = ""
        for d in documents:
            for line in d.page_content.splitlines():
                line = line.strip()
                if line.startswith("Bachelor of Science") and ".." not in line:
                    current = line
            programme_by_page[d.metadata.get("page", 0)] = current

        # Put the programme name at the top of every chunk
        for chunk in chunks:
            prog = programme_by_page.get(chunk.metadata.get("page", 0), "")
            if prog:
                chunk.page_content = (
                    f"[Programme: {prog}]\n{chunk.page_content}"
                )

        if not chunks:
            raise ValueError("No extractable text found in PDF.")

        for chunk in chunks:
            chunk.metadata["file_hash"] = file_hash
            chunk.metadata["filename"] = filename
            chunk.metadata["source"] = saved_name

        chunk_ids = [f"{file_hash}_{i}" for i in range(len(chunks))]

        vectorstore.add_documents(documents=chunks, ids=chunk_ids)

        return (
            f"Successfully indexed {filename} "
            f"({len(chunks)} chunks)"
        )

    except Exception:
        partial = vectorstore.get(where={"file_hash": file_hash})
        if partial["ids"]:
            vectorstore.delete(ids=partial["ids"])

        pdf_path.unlink(missing_ok=True)
        raise


def list_documents():
    """Return the PDFs stored in the data folder."""
    return sorted(DATA_DIR.glob("*.pdf"))


if __name__ == "__main__":
    import sys

    class _LocalFile:
        """Mimics the Streamlit uploaded file."""
        def __init__(self, path):
            self.name = path.name
            self._bytes = path.read_bytes()

        def getvalue(self):
            return self._bytes

    for arg in sys.argv[1:]:
        print(ingest_pdf(_LocalFile(Path(arg))))