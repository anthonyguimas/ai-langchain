from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from src.common.display import SEPARATOR
from src.common.llm import get_model

LIMITE_CARACTERES = 280

SYSTEM_PROMPT = (
    "Você é um assistente especialista em criar conteúdo para o twitter e tem como objetivo "
    "criar os melhores tweets virais sobre o tema que o usuário te passar. Seja criativo e atenda "
    f"ao padrão de {LIMITE_CARACTERES} caracteres do twitter.\n"
    "Orientação:\n"
    "- Crie apenas o numero de tweets informado.\n"
    "- Separe cada um deles por uma quebra de linha."
)


def separador_de_tweet(entrada: str) -> list[str]:
    return [linha.strip() for linha in entrada.split("\n") if linha.strip()]


def relatorio_de_caracteres(tweets: list[str]) -> dict:
    return {"tweets": tweets, "num_caract": [len(tweet) for tweet in tweets]}


def build_chain():
    prompt = ChatPromptTemplate([
        ("system", SYSTEM_PROMPT),
        ("human", "Crie um total de {numero_de_publicacoes} tweets sobre o tema {input_tema}."),
    ])
    return (
        prompt
        | get_model(temperature=0.5)
        | StrOutputParser()
        | RunnableLambda(separador_de_tweet)
        | RunnableLambda(relatorio_de_caracteres)
    )


def imprime_relatorio(relatorio: dict) -> None:
    print(relatorio)
    print(SEPARATOR)
    for indice, (tweet, num_caract) in enumerate(zip(relatorio["tweets"], relatorio["num_caract"]), start=1):
        print(f"Tweet {indice}: {tweet}")
        print(f"Total de caracteres: {num_caract}")
        if num_caract <= LIMITE_CARACTERES:
            print("Validação: OK")
        else:
            print(f"Validação: Tweet supera o limite de {LIMITE_CARACTERES} caracteres")
        print(SEPARATOR)


def main() -> None:
    imprime_relatorio(build_chain().invoke({"numero_de_publicacoes": 3, "input_tema": "tecnologia"}))


if __name__ == "__main__":
    main()
