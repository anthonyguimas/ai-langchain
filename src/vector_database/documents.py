from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

DATA_DIR = Path(__file__).parent
COLLECTION_NAME = "ai_text"
SAMPLE_QUERY = "Na expansão da inteligência artificial quais questões importantes são levantadas?"


def load_and_split(chunk_size: int = 1000) -> list[Document]:
    documents = TextLoader(DATA_DIR / "text_example.txt", encoding="utf-8").load()
    splitter = CharacterTextSplitter(separator="\n\n", chunk_size=chunk_size, chunk_overlap=0)
    return splitter.split_documents(documents)
