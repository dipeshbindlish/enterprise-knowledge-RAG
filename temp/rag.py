from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import pipeline
from tools import get_financials
from utils.timer import time_it
from utils.config import MODEL_NAME, EMBEDDING_MODEL, TOP_K
from utils.logger import get_logger

logger = get_logger()

# Load embeddings
embeddings = HuggingFaceEmbeddings(model=EMBEDDING_MODEL)

# Load vector DB
db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
retriever = db.as_retriever(search_kwargs={"k": TOP_K})

# Load LLM (use faster one)
pipe = pipeline(
    "text-generation", model=MODEL_NAME, max_new_tokens=150
)


@time_it
def agent(query):

    if "revenue" in query.lower():
        data = get_financials()

        prompt = f"""
You are a financial analyst.

Use the data below.

Data:
{data}

Question:
{query}

Answer:
"""
    else:
        docs = retriever.invoke(query)
        context = "\n\n".join([d.page_content[:400] for d in docs])

        prompt = f"""
Answer ONLY from context.

Context:
{context}

Question:
{query}

Answer:
"""

    response = pipe(prompt)[0]["generated_text"]
    return response.split("Answer:")[-1].strip()


if __name__ == "__main__":
    from queries import queries

    for q in queries:
        logger.info(f"\nQ: {q}")
        logger.info(f"A: {agent(q)}")
