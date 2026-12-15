from pathlib import Path

from langchain_core.documents import Document

from src.common.display import SEPARATOR

DATA_DIR = Path(__file__).parent

TEXTO_EXEMPLO = """A inteligência artificial (IA) é uma área da ciência da computação que tem revolucionado diversas \
indústrias e aspectos da vida cotidiana. Mas, o que realmente significa "inteligência artificial"? Trata-se de sistemas \
computacionais capazes de realizar tarefas que, anteriormente, só poderiam ser executadas por seres humanos, como \
reconhecimento de fala, tomada de decisão e aprendizado com dados. Impressionante, não é? Esses sistemas utilizam \
algoritmos avançados e grandes volumes de dados para identificar padrões, adaptarem-se a novas situações e fornecerem \
soluções inovadoras.

Um dos maiores avanços recentes em IA é o aprendizado profundo (ou deep learning). Essa técnica permite que máquinas \
realizem tarefas extremamente complexas, como diagnosticar doenças a partir de imagens médicas ou até mesmo compor \
músicas! Curioso como isso funciona? Redes neurais artificiais – inspiradas no funcionamento do cérebro humano – \
processam informações em múltiplas camadas, identificando nuances que seriam impossíveis para métodos tradicionais. \
Como resultado, a IA tem transformado áreas como saúde, finanças e transporte, promovendo eficiência e inovação em \
escala global.

No entanto, a expansão da inteligência artificial também levanta questões importantes. Estamos preparados para lidar \
com os desafios éticos que a IA traz? Por exemplo: como garantir que algoritmos de IA sejam imparciais e inclusivos? \
Além disso, há preocupações sobre o impacto no mercado de trabalho – algumas profissões podem ser substituídas por \
máquinas. Apesar desses desafios, uma coisa é certa: a inteligência artificial já não é mais uma tecnologia do futuro; \
é uma realidade do presente, moldando o mundo ao nosso redor com potencial ilimitado!"""


def documentos_exemplo() -> list[Document]:
    return [Document(page_content=TEXTO_EXEMPLO)]


def imprime_chunks(chunks: list[Document]) -> None:
    print(f"Total de chunks: {len(chunks)}")
    for indice, chunk in enumerate(chunks):
        print(SEPARATOR)
        print(f"Chunk {indice} ({len(chunk.page_content)} caracteres)")
        print(f"Conteúdo:\n{chunk.page_content}\n")
        print(f"Metadado: {chunk.metadata}")
    print(SEPARATOR)
