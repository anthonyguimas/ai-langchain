"""Chatbot de atendimento com memória limitada: o modelo só vê as últimas mensagens.

O histórico completo continua salvo no banco; o trimmer só corta o que é enviado ao modelo,
o que reduz custo/tokens em conversas longas.

Execute: python -m src.memory.arq_py_aula_10.chatbot_atendimento_com_memoria_com_trimmer [session_id]
"""

import sys
from operator import itemgetter

from langchain_core.messages import trim_messages
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory

from src.memory.clinica import build_chain, conversar, get_session_history

MAX_MENSAGENS = 2


def build_chatbot(max_mensagens: int = MAX_MENSAGENS) -> Runnable:
    trimmer = trim_messages(
        strategy="last",
        max_tokens=max_mensagens,
        token_counter=len, 
        start_on="human",   
    )
    chain_com_trimming = RunnablePassthrough.assign(history=itemgetter("history") | trimmer) | build_chain()
    return RunnableWithMessageHistory(
        chain_com_trimming,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )


def main() -> None:
    session_id = sys.argv[1] if len(sys.argv) > 1 else "1"
    conversar(build_chatbot(), session_id)


if __name__ == "__main__":
    main()
