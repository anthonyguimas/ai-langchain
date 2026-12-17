from langchain_chroma import Chroma

from src.common.display import section
from src.common.llm import get_embeddings
from src.text_splitters.splitters import imprime_chunks
from src.vector_database.documents import COLLECTION_NAME, DATA_DIR, SAMPLE_QUERY, load_and_split

CHROMA_DIR = DATA_DIR / "chroma_db"


def get_vector_store() -> Chroma:
    if CHROMA_DIR.exists():
        print(f"Banco encontrado em {CHROMA_DIR}, pulando a indexação.")
        return Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=str(CHROMA_DIR),
        )

    print(f"Banco não encontrado, indexando os chunks em {CHROMA_DIR}.")
    chunks = load_and_split()
    imprime_chunks(chunks)
    return Chroma.from_documents(
        chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )


def main() -> None:
    section("Conectando ao Chroma local")
    vector_store = get_vector_store()

    section(f"Busca por similaridade: {SAMPLE_QUERY}")
    imprime_chunks(vector_store.similarity_search(SAMPLE_QUERY, k=2))


if __name__ == "__main__":
    main()
