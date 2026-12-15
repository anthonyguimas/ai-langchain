from langchain_text_splitters import MarkdownHeaderTextSplitter

from src.text_splitters.splitters import DATA_DIR, imprime_chunks

HEADERS_TO_SPLIT_ON = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]


def main() -> None:
    markdown = (DATA_DIR / "exemplo_markdown.md").read_text(encoding="utf-8")
    splitter = MarkdownHeaderTextSplitter(HEADERS_TO_SPLIT_ON)
    imprime_chunks(splitter.split_text(markdown))


if __name__ == "__main__":
    main()
