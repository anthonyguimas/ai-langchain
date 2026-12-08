from langchain_community.document_loaders import PyPDFLoader

from src.read_text.loaders import DATA_DIR, imprime_documentos


def main() -> None:
    loader = PyPDFLoader(DATA_DIR / "exemplo_arquivo.pdf")
    imprime_documentos(loader.load(), rotulo="Página")


if __name__ == "__main__":
    main()
