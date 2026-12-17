import os

from langchain_qdrant import QdrantVectorStore

from src.common.display import section
from src.common.llm import get_embeddings
from src.text_splitters.splitters import imprime_chunks
from src.vector_database.documents import COLLECTION_NAME, SAMPLE_QUERY, load_and_split


def _qdrant_config() -> dict:
    url, api_key = os.getenv("QDRANT_URL"), os.getenv("QDRANT_API_KEY")
    if not url or not api_key:
        raise RuntimeError("Defina QDRANT_URL e QDRANT_API_KEY no arquivo .env")
    return {"url": url, "api_key": api_key, "collection_name": COLLECTION_NAME}


def index_documents() -> None:
    config = _qdrant_config()
    chunks = load_and_split()
    imprime_chunks(chunks)
    QdrantVectorStore.from_documents(
        chunks,
        embedding=get_embeddings(),
        prefer_grpc=True,
        force_recreate=True,
        **config,
    )
    print(f"{len(chunks)} chunks indexados na coleção '{COLLECTION_NAME}'.")


def search() -> None:
    vector_store = QdrantVectorStore.from_existing_collection(embedding=get_embeddings(), **_qdrant_config())
    query = input("Consulta (Enter para usar o exemplo): ").strip() or SAMPLE_QUERY
    section(f"Busca por similaridade: {query}")
    imprime_chunks(vector_store.similarity_search(query, k=2))


ACTIONS = {
    "1": ("Indexar o texto de exemplo (recria a coleção)", index_documents),
    "2": ("Buscar na coleção existente", search),
}


def main() -> None:
    while True:
        section("Qdrant Cloud")
        for key, (label, _) in ACTIONS.items():
            print(f"{key} -> {label}")
        print("q -> Sair")

        option = input("Escolha uma opção: ").strip().lower()
        if option == "q":
            break
        if option not in ACTIONS:
            print("Opção inválida.")
            continue
        ACTIONS[option][1]()


if __name__ == "__main__":
    main()
