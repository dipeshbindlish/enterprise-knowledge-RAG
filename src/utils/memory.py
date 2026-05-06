from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np

class Memory:
    def __init__(self, max_items=5):
        self.buffer = []
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    def add(self, query, answer):
        text = f"Q: {query} A: {answer}"
        vector = self.embeddings.embed_query(text)

        self.buffer.append({
            "text": text,
            "vector": vector
        })

        if len(self.buffer) > 5:
            self.buffer.pop(0)

    def get_relevant(self, query, k=2):
        if not self.buffer:
            return ""

        query_vec = self.embeddings.embed_query(query)

        scores = []
        for item in self.buffer:
            score = np.dot(query_vec, item["vector"])
            scores.append((score, item["text"]))

        scores.sort(reverse=True)

        return "\n".join([s[1] for s in scores[:k]])