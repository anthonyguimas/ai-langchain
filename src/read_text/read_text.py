from langchain_community.document_loaders import TextLoader

from src.read_text.loaders import DATA_DIR, imprime_documentos


def main() -> None:
    loader = TextLoader(DATA_DIR / "exemplo_arquivo.txt", encoding="utf-8")
    imprime_documentos(loader.load())


if __name__ == "__main__":
    main()
