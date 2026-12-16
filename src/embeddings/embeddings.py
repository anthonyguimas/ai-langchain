from src.common.display import section, show
from src.common.llm import get_embeddings

DOCUMENTOS = [
    "Olá!",
    "Quantos anos você tem?",
    "Qual seu nome?",
    "Meu amigo se chama flávio",
    "Oi!",
]

PERGUNTA = "Qual é o nome do seu amigo?"


def main() -> None:
    embeddings_model = get_embeddings()

    section("Embeddings dos documentos")
    vetores = embeddings_model.embed_documents(DOCUMENTOS)
    show("Quantidade de vetores (um por documento)", len(vetores))
    show("Dimensão de cada vetor", len(vetores[0]))

    section("Embedding da pergunta")
    vetor_pergunta = embeddings_model.embed_query(PERGUNTA)
    show("Dimensão do vetor (igual à dos documentos, pois o modelo é o mesmo)", len(vetor_pergunta))
    show("Primeiros 5 valores do vetor", vetor_pergunta[:5])


if __name__ == "__main__":
    main()
