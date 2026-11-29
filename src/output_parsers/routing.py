from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

PERGUNTA_EXEMPLO = "Me diga quanto está o dollar."

SYSTEM_PROMPT = (
    "Se a pergunta do usuário for relacionado ao setor financeiro, a escolha deve ser 1, "
    "caso contrário a escolha pode ser qualquer numero diferente de 1.\n"
    "{format_instructions}\n"
    "Pergunta Usuário: {pergunta_user}"
)


class Rota(BaseModel):
    escolha: int = Field(description="Rota escolhida")
    pensamento: str = Field(description="Campo para o pensamento que levou a decisão da rota escolhida")


def build_routing_prompt(parser: BaseOutputParser) -> ChatPromptTemplate:
    return ChatPromptTemplate(
        [("system", SYSTEM_PROMPT)],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
