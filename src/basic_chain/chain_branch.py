from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from src.common.display import SEPARATOR
from src.common.llm import get_model

MENSAGEM_ATENDIMENTO_HUMANO = (
    "Atendimento redirecionado para um humano. Favor aguardar alguns minutos que já vamos te atender!"
)

SYSTEM_ROTEAMENTO = """Você é um especialista em classificação. Você receberá perguntas do usuário e precisará \
classificar, de forma booleana, se o usuário está solicitando conversar com um atendente humano ou não.

{format_instructions}
"""

SYSTEM_CHATBOT = """Você é um assistente de uma clinica odontológica e tem como objetivo responder à perguntas dos \
clientes. A seguir você encontra a FAQ do nosso site, use essas informações para realizar o atendimento e tirar \
dúvidas. Caso você desconheça alguma informação, não invente. Seja sempre amigável e esteja disposto a ajudar!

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
Se tiver mais dúvidas, entre em contato conosco! 😊
"""


class Rota(BaseModel):
    opcao: bool = Field(description="Defina True se necessitar atendimento humano e false caso contrário.")
    pergunta_user: str = Field(description="Colocar neste parametro a pergunta do usuário sem alterá-la.")


def build_chain_roteamento(model):
    parser = PydanticOutputParser(pydantic_object=Rota)
    prompt = ChatPromptTemplate(
        [("system", SYSTEM_ROTEAMENTO), ("human", "{pergunta_user}")],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    return prompt | model | parser


def build_chain_chatbot(model):
    prompt = ChatPromptTemplate([("system", SYSTEM_CHATBOT), ("human", "{pergunta_user}")])
    return prompt | model | StrOutputParser()


def build_chain():
    model = get_model(temperature=0.2)
    chain_chatbot = build_chain_chatbot(model)

    def executa_roteamento(rota: Rota):
        if rota.opcao:
            print(f"Opção classe Pydantic: {rota.opcao} (Atendimento humano)")
            return MENSAGEM_ATENDIMENTO_HUMANO
        print(f"Opção classe Pydantic: {rota.opcao} (Atendimento Chatbot)")
        return RunnableLambda(lambda r: {"pergunta_user": r.pergunta_user}) | chain_chatbot

    return build_chain_roteamento(model) | RunnableLambda(executa_roteamento)


def main() -> None:
    resposta = build_chain().invoke({"pergunta_user": "Quais serviços a clínica oferece?"})
    print(SEPARATOR)
    print(resposta)
    print(SEPARATOR)


if __name__ == "__main__":
    main()
