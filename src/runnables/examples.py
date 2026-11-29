from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from src.common.display import show


def add_one(x: int) -> int:
    return x + 1


def mul_two(x: int) -> int:
    return x * 2


def mul_three(x: int) -> int:
    return x * 3


def to_upper(entrada: str) -> str:
    return entrada.upper()


def runnable_lambda() -> None:
    show("Exemplo 1 - RunnableLambda", RunnableLambda(add_one).invoke(1))


def runnable_sequence() -> None:
    sequence = RunnableLambda(add_one) | RunnableLambda(mul_two)
    show("Exemplo 2 - RunnableSequence", sequence.invoke(1))


def runnable_parallel() -> None:
    sequence = RunnableLambda(add_one) | {
        "mul_two": RunnableLambda(mul_two),
        "mul_three": RunnableLambda(mul_three),
    }
    show("Exemplo 3 - RunnableParallel", sequence.invoke(1))


def runnable_passthrough() -> None:
    chain = RunnablePassthrough() | RunnablePassthrough() | RunnablePassthrough()
    show("Exemplo 4 - RunnablePassthrough", chain.invoke("Olá"))


def passthrough_com_lambda() -> None:
    chain = RunnablePassthrough() | RunnableLambda(to_upper) | RunnablePassthrough()
    show("Exemplo 5 - RunnablePassthrough + RunnableLambda", chain.invoke("olá"))


def operador_assign() -> None:
    chain = RunnablePassthrough() | RunnablePassthrough.assign(multiplica_3=lambda x: x["num"] * 3)
    show("Exemplo 6 - Operador Assign", chain.invoke({"num": 1}))


def main() -> None:
    runnable_lambda()
    runnable_sequence()
    runnable_parallel()
    runnable_passthrough()
    passthrough_com_lambda()
    operador_assign()


if __name__ == "__main__":
    main()
