from pathlib import Path

from langchain_core.documents import Document

from src.common.display import SEPARATOR

DATA_DIR = Path(__file__).parent


def imprime_documentos(documentos: list[Document], rotulo: str = "Documento") -> None:
    print(f"Total de documentos carregados: {len(documentos)}")
    for indice, documento in enumerate(documentos):
        print(SEPARATOR)
        print(f"{rotulo} {indice}")
        print(f"Conteúdo:\n{documento.page_content}\n")
        print(f"Metadado: {documento.metadata}")
    print(SEPARATOR)
