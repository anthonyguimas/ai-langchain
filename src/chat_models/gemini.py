import time

from langchain_google_genai.chat_models import GoogleAPIError

from src.common.display import SEPARATOR, show
from src.common.llm import get_model

MAX_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 5


def invoke_with_retry(model, question: str):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return model.invoke(question)
        except GoogleAPIError as error:
            if "503" in str(error) and attempt < MAX_ATTEMPTS:
                print(f"Servidores ocupados (503). Tentando novamente em {RETRY_DELAY_SECONDS}s... ({attempt}/{MAX_ATTEMPTS})")
                time.sleep(RETRY_DELAY_SECONDS)
            else:
                raise


def main() -> None:
    print("Enviando pergunta para o Gemini...")
    resposta = invoke_with_retry(
        get_model(),
        "Olá como você está? Atualmente eu estou fazendo um projeto em langchain o que você acha disso?",
    )
    show("Resposta AIMessage", resposta)
    show("Resposta somente texto", resposta.text)
    print(SEPARATOR)


if __name__ == "__main__":
    main()
