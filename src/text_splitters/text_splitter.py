from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

from src.common.display import section
from src.text_splitters.splitters import documentos_exemplo, imprime_chunks


def split_por_caracteres(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=40,
        chunk_overlap=5,
        length_function=len,
        separators=[""],
    )
    return splitter.split_documents(docs)


def split_por_tokens(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=100,
        chunk_overlap=20,
        separators=[""],
    )
    return splitter.split_documents(docs)


def split_por_paragrafos(docs: list[Document]) -> list[Document]:
    splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=False,
    )
    return splitter.split_documents(docs)


def main() -> None:
    docs = documentos_exemplo()

    section("Exemplo 1: chunks por quantidade de caracteres")
    imprime_chunks(split_por_caracteres(docs))

    section("Exemplo 2: chunks por quantidade de tokens")
    imprime_chunks(split_por_tokens(docs))

    section("Exemplo 3: chunks por parágrafos")
    imprime_chunks(split_por_paragrafos(docs))


if __name__ == "__main__":
    main()
