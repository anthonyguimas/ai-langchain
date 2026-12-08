import os

os.environ.setdefault("USER_AGENT", "ai-langchain-study")

from langchain_community.document_loaders import WebBaseLoader

from src.read_text.loaders import imprime_documentos

PAGE_URL = "https://python.langchain.com/docs/introduction/"


def main() -> None:
    loader = WebBaseLoader(web_paths=[PAGE_URL])
    imprime_documentos(loader.load(), rotulo="Página")


if __name__ == "__main__":
    main()
