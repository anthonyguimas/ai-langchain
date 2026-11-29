from langchain_core.prompts import ChatPromptTemplate

from src.common.display import section
from src.common.llm import get_model


def chain_simples(model) -> None:
    section("Exemplo Chain 1")
    prompt = ChatPromptTemplate([("user", "Escreva um poema em {lingua} sobre o tema: {assunto}")])
    chain = prompt | model
    print(chain.invoke({"lingua": "pt-br", "assunto": "frutas"}).text)


def chain_com_system(model) -> None:
    section("Exemplo Chain 2")
    prompt = ChatPromptTemplate([
        ("system", "Você é um poeta brasileiro famoso e escreve poemas de no máximo {n_versos} versos."),
        ("human", "Escreva para mim um poema sobre {assunto}."),
    ])
    chain = prompt | model
    print(chain.invoke({"n_versos": "10", "assunto": "navios"}).text)


def main() -> None:
    model = get_model()
    chain_simples(model)
    chain_com_system(model)


if __name__ == "__main__":
    main()
