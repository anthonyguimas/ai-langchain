from langchain_core.output_parsers import JsonOutputParser

from src.common.display import SEPARATOR, section, show
from src.common.llm import get_model
from src.output_parsers.routing import PERGUNTA_EXEMPLO, Rota, build_routing_prompt


def run(parser: JsonOutputParser) -> dict:
    chain = build_routing_prompt(parser) | get_model(temperature=0) | parser
    output = chain.invoke({"pergunta_user": PERGUNTA_EXEMPLO})
    show("Tipo da saída", type(output))
    show("Saída estruturada", output)
    return output


def json_livre() -> None:
    section("JsonOutputParser sem schema")
    output = run(JsonOutputParser())
    print(SEPARATOR)
    for indice, (chave, valor) in enumerate(list(output.items())[:2], start=1):
        print(f"Valor do parâmetro da chave {indice} ({chave}): {valor}")


def json_com_pydantic() -> None:
    section("JsonOutputParser com schema Pydantic")
    output = run(JsonOutputParser(pydantic_object=Rota))
    print(SEPARATOR)
    print(f"Valor do parâmetro 'escolha': {output['escolha']}")
    print(f"Valor do parâmetro 'pensamento': {output['pensamento']}")


def main() -> None:
    json_livre()
    json_com_pydantic()
    print(SEPARATOR)


if __name__ == "__main__":
    main()
