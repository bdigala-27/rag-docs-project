from llama_index.core import SimpleDirectoryReader

def load_documents(path: str):
    reader = SimpleDirectoryReader(path)
    documents = reader.load_data()
    return documents
