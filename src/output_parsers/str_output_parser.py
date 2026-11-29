from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.common.display import SEPARATOR, show
from src.common.llm import get_model

VARIAVEIS = {"lingua": "pt-br", "assunto": "frutas"}


def main() -> None:
    model = get_model()
    prompt = ChatPromptTemplate([("user", "Escreva um poema em {lingua} sobre o tema: {assunto}")])

    sem_parser = (prompt | model).invoke(VARIAVEIS)
    show("Sem parser - tipo", type(sem_parser))
    show("Sem parser - conteúdo", sem_parser.text)

    com_parser = (prompt | model | StrOutputParser()).invoke(VARIAVEIS)
    show("Com StrOutputParser - tipo", type(com_parser))
    show("Com StrOutputParser - conteúdo", com_parser)
    print(SEPARATOR)


if __name__ == "__main__":
    main()
