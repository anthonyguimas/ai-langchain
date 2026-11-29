from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

from src.common.display import SEPARATOR, show


def conta_caracteres(entrada: dict) -> int:
    return len(entrada["input"])


def transforma(entrada: dict) -> str:
    return entrada["input"] + " Conseguiu!"


def build_chain():
    recebe_entrada = RunnablePassthrough()
    adiciona_contagem = RunnablePassthrough.assign(num_caract=RunnableLambda(conta_caracteres))
    processa_em_paralelo = RunnableParallel({
        "transformar_entrada": RunnableLambda(transforma),
        "passa_para_frente": RunnablePassthrough(),
    })
    saida = RunnablePassthrough()
    return recebe_entrada | adiciona_contagem | processa_em_paralelo | saida


def main() -> None:
    show("Resposta do desafio", build_chain().invoke({"input": "Parabéns Você"}))
    print(SEPARATOR)


if __name__ == "__main__":
    main()
