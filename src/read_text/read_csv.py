from langchain_community.document_loaders.csv_loader import CSVLoader

from src.read_text.loaders import DATA_DIR, imprime_documentos


def main() -> None:
    loader = CSVLoader(DATA_DIR / "exemplo_arquivo.csv", encoding="utf-8", csv_args={"delimiter": ";"})
    imprime_documentos(loader.load(), rotulo="Linha")


if __name__ == "__main__":
    main()
