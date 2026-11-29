from src.common.llm import get_model


def main() -> None:
    resposta = get_model().invoke("Este é um teste. Se você recebeu a requisição responda 'Teste OK'.")
    print(resposta.text)


if __name__ == "__main__":
    main()
