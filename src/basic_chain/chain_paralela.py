from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from src.common.llm import get_model

SYSTEM_CRITICO = "Você é um analista crítico de filmes de cinema"

MOVIE_REVIEW = """Crítica de "O Gladiador 2"
"O Gladiador 2", dirigido por Ridley Scott, chega aos cinemas com a expectativa de reviver a grandiosidade épica de \
seu antecessor. No entanto, apesar do histórico impressionante de Scott, que inclui clássicos como "Blade Runner" e \
"Alien", o filme parece tropeçar em sua própria ambição.

Desde o início, o filme tenta inovar ao incorporar cenas animadas e elementos de inteligência artificial, \
possivelmente como uma homenagem ao primeiro "Gladiador". No entanto, essa escolha estética, embora ousada, \
não se integra de maneira fluida à narrativa, criando uma desconexão que pode confundir o espectador.

A tentativa de trazer novidade às lutas no Coliseu, com a introdução de navios vikings e tubarões, é um exemplo \
de como o filme busca surpreender. No entanto, essas cenas acabam por sacrificar a autenticidade histórica em prol \
do espetáculo, o que pode afastar aqueles que esperavam uma representação mais fiel das arenas romanas. A inclusão \
de macacos em combate, por sua vez, remete a outras franquias cinematográficas, diluindo ainda mais a originalidade \
do enredo.

Apesar dessas escolhas questionáveis, é importante reconhecer o esforço de Scott em tentar oferecer algo novo e \
visualmente impactante. No entanto, a falta de uma pesquisa histórica mais aprofundada se faz sentir, e o filme \
poderia ter se beneficiado de uma abordagem mais cuidadosa nesse aspecto.

Em suma, "O Gladiador 2" é uma obra que, embora repleta de potencial e com momentos de brilho visual, acaba por se \
perder em sua tentativa de inovar. Para os fãs do gênero e do diretor, pode ser uma experiência mista, que levanta \
questões sobre até que ponto a inovação deve ir sem comprometer a essência e a coerência da narrativa.
"""


def chain_de_analise(model, tipo: str):
    prompt = ChatPromptTemplate([
        ("system", SYSTEM_CRITICO),
        ("human", f"Dado este review estruturado: {{review_estruturado}}, liste os pontos {tipo} do filme."),
    ])
    return prompt | model | StrOutputParser()


def combina_analises(entrada: dict) -> str:
    return f"Análise positiva:\n{entrada['positiva']}\n\nAnálise negativa:\n{entrada['negativa']}"


def build_chain():
    model = get_model(temperature=0.2)
    estrutura_review = ChatPromptTemplate([
        ("system", "Você é um escritor especialista em análises de review de filmes de cinema."),
        ("human", "Liste de forma estruturada os principais detalhes e pontos de vistas apresentados na seguinte "
                  "review entregue pelo usuário, não invente nada, apenas capture as principais informações "
                  "apresentadas. Review: {movie_review}."),
    ])
    return (
        estrutura_review
        | model
        | StrOutputParser()
        | RunnableLambda(lambda review: {"review_estruturado": review})
        | {
            "positiva": chain_de_analise(model, "positivos"),
            "negativa": chain_de_analise(model, "negativos"),
        }
        | RunnableLambda(combina_analises)
    )


def main() -> None:
    print(build_chain().invoke({"movie_review": MOVIE_REVIEW}))


if __name__ == "__main__":
    main()
