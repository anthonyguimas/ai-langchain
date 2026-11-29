from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.common.llm import get_model

SYSTEM_PROMPT = (
    "Você é um assistente especialista em criar conteúdo para o twitter e tem como objetivo "
    "criar os melhores tweets virais sobre o tema que o usuário te passar. Seja criativo e atenda "
    "ao padrão de 280 caracteres do twitter."
)


def build_chain():
    prompt = ChatPromptTemplate([
        ("system", SYSTEM_PROMPT),
        ("human", "Crie um total de {numero_de_publicacoes} tweets sobre o tema {input_tema}."),
    ])
    return prompt | get_model(temperature=0.5) | StrOutputParser()


def main() -> None:
    print(build_chain().invoke({"numero_de_publicacoes": 3, "input_tema": "tecnologia"}))


if __name__ == "__main__":
    main()
