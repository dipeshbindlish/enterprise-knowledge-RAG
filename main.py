from src.agents.agent_graph import graph
from src.utils.logger import get_logger

logger = get_logger()

if __name__ == "__main__":
    query = "Compare Tesla revenue 2023 vs 2024"

    logger.info(f"Query: {query}")

    result = graph.invoke({"query": query})

    logger.info(f"Answer: {result['answer']}")