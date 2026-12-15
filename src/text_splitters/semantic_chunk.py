from langchain_experimental.text_splitter import SemanticChunker

from src.common.llm import get_embeddings
from src.text_splitters.splitters import documentos_exemplo, imprime_chunks


def main() -> None:
    splitter = SemanticChunker(get_embeddings())
    imprime_chunks(splitter.split_documents(documentos_exemplo()))


if __name__ == "__main__":
    main()
