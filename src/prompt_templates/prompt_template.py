from langchain_core.messages import HumanMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
    PromptTemplate,
)

from src.common.display import section

PROMPT = "Gere para mim um poema sobre: {assunto}. Escreva em {lingua}"
SYSTEM = "Você é um assistente de IA com habilidade de escritor de poesia."
VARIAVEIS = {"assunto": "navegação", "lingua": "pt-br"}


def prompt_template_simples() -> None:
    section("Exemplo 1 - PromptTemplate")
    print(PromptTemplate.from_template(PROMPT).invoke(VARIAVEIS))


def chat_prompt_template_string() -> None:
    section("Exemplo 2 - ChatPromptTemplate com string")
    print(ChatPromptTemplate([PROMPT]).invoke(VARIAVEIS))


def chat_prompt_template_human_message() -> None:
    section("Exemplo 2 - Alternativa 1 - HumanMessagePromptTemplate")
    prompt = ChatPromptTemplate([HumanMessagePromptTemplate.from_template(PROMPT)])
    print(prompt.invoke(VARIAVEIS))


def chat_prompt_template_tupla() -> None:
    section("Exemplo 2 - Alternativa 2 - Tupla (role, mensagem)")
    print(ChatPromptTemplate([("user", PROMPT)]).invoke(VARIAVEIS))


def chat_prompt_template_com_system() -> None:
    section("Exemplo 3 - Mensagem de sistema")
    prompt = ChatPromptTemplate([("system", SYSTEM), ("user", PROMPT)])
    print(prompt.invoke(VARIAVEIS))


def chat_prompt_template_placeholder() -> None:
    section("Exemplo 3 - Alternativa 1 - MessagesPlaceholder")
    prompt = ChatPromptTemplate([("system", SYSTEM), MessagesPlaceholder("msgs_user")])
    mensagens = [HumanMessage(content="Gere para mim um poema sobre: navegação. Escreva em pt-br")]
    print(prompt.invoke({"msgs_user": mensagens}))


def main() -> None:
    prompt_template_simples()
    chat_prompt_template_string()
    chat_prompt_template_human_message()
    chat_prompt_template_tupla()
    chat_prompt_template_com_system()
    chat_prompt_template_placeholder()


if __name__ == "__main__":
    main()
