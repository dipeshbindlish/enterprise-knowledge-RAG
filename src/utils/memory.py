class Memory:
    def __init__(self, max_items=5):
        self.buffer = []
        self.max_items = max_items

    def add(self, query, answer):
        self.buffer.append({"query": query, "answer": answer})
        if len(self.buffer) > self.max_items:
            self.buffer.pop(0)

    def get_context(self):
        return "\n".join(
            [f"Q: {m['query']}\nA: {m['answer']}" for m in self.buffer]
        )