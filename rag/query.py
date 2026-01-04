from llama_index.core import Settings
from llama_index.llms.huggingface import HuggingFaceLLM


def ask_question(index, question: str):
    llm = HuggingFaceLLM(
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        tokenizer_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        max_new_tokens=256,
        context_window=2048
    )

    Settings.llm = llm   # 👈 prevents OpenAI default

    query_engine = index.as_query_engine()
    response = query_engine.query(question)
    return response
