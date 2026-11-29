from langchain_core.output_parsers import PydanticOutputParser

from src.common.display import SEPARATOR, show
from src.common.llm import get_model
from src.output_parsers.routing import PERGUNTA_EXEMPLO, Rota, build_routing_prompt


def main() -> None:
    parser = PydanticOutputParser(pydantic_object=Rota)
    chain = build_routing_prompt(parser) | get_model(temperature=0) | parser
    output = chain.invoke({"pergunta_user": PERGUNTA_EXEMPLO})

    show("Tipo da saída", type(output))
    show("Saída estruturada", output)
    print(SEPARATOR)
    print(f"Valor do parâmetro 'escolha': {output.escolha}")
    print(f"Valor do parâmetro 'pensamento': {output.pensamento}")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
