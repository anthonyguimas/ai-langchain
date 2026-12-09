"""Peças compartilhadas pelos chatbots de atendimento com memória."""

import json
import sqlite3
from pathlib import Path

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable

from src.common.llm import get_model

DB_PATH = Path(__file__).parent / "memory.db"

SYSTEM_PROMPT = """Você é um assistente de uma clínica odontológica e tem como objetivo responder às perguntas \
dos clientes. A seguir você encontra a FAQ do nosso site: use essas informações para realizar o atendimento e \
tirar dúvidas. Caso você desconheça alguma informação, não invente. Seja sempre amigável e esteja disposto a ajudar!

**FAQ - Clínica Odontológica**
1. **Quais serviços a clínica oferece?**
   Oferecemos tratamentos como limpeza dental, clareamento, ortodontia, implantes, próteses, tratamento de canal e estética dental.
2. **A clínica aceita convênios?**
   Sim, trabalhamos com os principais convênios odontológicos. Consulte nossa equipe para verificar se aceitamos o seu.
3. **Como agendar uma consulta?**
   Você pode agendar sua consulta pelo telefone, WhatsApp ou diretamente em nosso site.
4. **Quanto tempo dura uma consulta?**
   Depende do procedimento, mas consultas de rotina geralmente duram entre 30 e 60 minutos.
5. **Vocês atendem emergências?**
   Sim, oferecemos atendimento emergencial para dores agudas, traumas ou casos de urgência.
6. **É possível parcelar tratamentos?**
   Sim, oferecemos opções de parcelamento. Entre em contato para conhecer os detalhes.
7. **Crianças podem ser atendidas na clínica?**
   Sim, contamos com profissionais especializados em odontopediatria para cuidar dos sorrisos dos pequenos.
8. **O clareamento dental é seguro?**
   Sim, nossos tratamentos de clareamento são realizados com técnicas e produtos seguros, supervisionados por especialistas.

Se tiver mais dúvidas, entre em contato conosco! 😊"""


class SQLiteChatHistory(BaseChatMessageHistory):
    """Histórico de mensagens persistido em SQLite, separado por session_id.

    Usa só o sqlite3 da biblioteca padrão (o SQLChatMessageHistory do
    langchain_community exige SQLAlchemy + greenlet e o pacote está sendo descontinuado).
    """

    def __init__(self, session_id: str, db_path: Path = DB_PATH):
        self.session_id = session_id
        self.db_path = db_path
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS messages ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT,"
                " session_id TEXT NOT NULL,"
                " message TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    @property
    def messages(self) -> list[BaseMessage]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT message FROM messages WHERE session_id = ? ORDER BY id",
                (self.session_id,),
            ).fetchall()
        return messages_from_dict([json.loads(row[0]) for row in rows])

    def add_messages(self, messages: list[BaseMessage]) -> None:
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO messages (session_id, message) VALUES (?, ?)",
                [(self.session_id, json.dumps(message_to_dict(m), ensure_ascii=False)) for m in messages],
            )

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (self.session_id,))


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    return SQLiteChatHistory(session_id)


def build_chain() -> Runnable:
    """Chain sem memória: recebe {"input", "history"} e devolve a resposta em texto."""
    prompt = ChatPromptTemplate([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])
    return prompt | get_model(temperature=0.2) | StrOutputParser()


def conversar(chatbot: Runnable, session_id: str) -> None:
    """Loop de conversa no terminal. Digite 'sair' para encerrar e 'limpar' para apagar o histórico."""
    config = {"configurable": {"session_id": session_id}}
    print(f"Sessão '{session_id}' — digite 'sair' para encerrar ou 'limpar' para apagar o histórico.")
    while True:
        try:
            pergunta = input("\nVocê: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not pergunta:
            continue
        if pergunta.lower() == "sair":
            break
        if pergunta.lower() == "limpar":
            get_session_history(session_id).clear()
            print("Histórico apagado.")
            continue
        print(f"Assistente: {chatbot.invoke({'input': pergunta}, config=config)}")
