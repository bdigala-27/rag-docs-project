from rag.ingest import load_documents
from rag.index import build_index
from rag.query import ask_question

def main():
    documents = load_documents("data/documents")
    index = build_index(documents)

    while True:
        question = input("\nAsk a question (or type 'exit'): ")
        if question.lower() == "exit":
            break

        answer = ask_question(index, question)
        print("\nAnswer:\n", answer)

if __name__ == "__main__":
    main()
