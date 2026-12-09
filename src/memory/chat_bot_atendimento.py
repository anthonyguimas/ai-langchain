"""Chatbot de atendimento que lembra de TODO o histórico da sessão (salvo em SQLite).

Execute: python -m src.memory.chat_bot_atendimento [session_id]
"""

import sys

from langchain_core.runnables import Runnable
from langchain_core.runnables.history import RunnableWithMessageHistory

from src.memory.clinica import build_chain, conversar, get_session_history


def build_chatbot() -> Runnable:
    return RunnableWithMessageHistory(
        build_chain(),
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )


def main() -> None:
    session_id = sys.argv[1] if len(sys.argv) > 1 else "1"
    conversar(build_chatbot(), session_id)


if __name__ == "__main__":
    main()
