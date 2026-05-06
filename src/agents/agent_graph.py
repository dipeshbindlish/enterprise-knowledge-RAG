from langgraph.graph import StateGraph
from typing import TypedDict, List
from src.tools.finance_tool import get_financials
from src.rag.retriever import retriever
from src.rag.generator import generate_answer
from src.utils.logger import get_logger
from src.tools.tool_registry import TOOLS
from src.utils.memory import Memory
from src.utils.timer import time_it

memory = Memory()

logger = get_logger()


class AgentState(TypedDict):
    query: str
    plan: List[str]
    tool_context: str
    rag_context: str
    answer: str
    retry: bool


@time_it
def planner(state: AgentState):
    query = state["query"]

    prompt = f"""
You are a planner.

Decide steps to answer the query.

Available actions:
- TOOL (for financial data)
- RAG (for document explanation)

Available Tools:
{TOOLS}

Return steps as a comma-separated list.

Example:
TOOL,RAG

Query:
{query}

Plan:
"""

    plan_text = generate_answer(prompt).upper()[:50]

    steps = []
    if "TOOL" in plan_text:
        steps.append("tool")
    if "RAG" in plan_text:
        steps.append("rag")

    if not steps:
        steps = ["rag"]

    logger.info(f"Plan: {steps}")

    return {"plan": steps}


@time_it
def synthesizer(state: AgentState):
    logger.info("Synthesizing final answer")


    mem_context = memory.get_relevant(state["query"])

    prompt = f"""
Answer the question using the data below.

Previous conversation:
{mem_context}

Structured Data:
{state.get('tool_context', '')}

Context:
{state.get('rag_context', '')}

Question:
{state['query']}

Give a short 2-3 line answer.
Do NOT repeat the question or instructions.
"""

    answer = generate_answer(prompt)

    if len(answer) > 20:
        memory.add(state["query"], answer)

    return {"answer": answer}


# def router(state):
#     query = state["query"]

#     tool_desc = "\n".join(
#         [f"{name}: {tool['description']}" for name, tool in TOOLS.items()]
#     )

#     prompt = f"""
# You are an AI decision system.

# Available tools:
# {tool_desc}

# Decide:
# - If query needs structured data → return TOOL
# - If query needs document explanation → return RAG

# Return ONLY one word:
# TOOL or RAG

# Query:
# {query}

# Answer:
# """

#     decision = generate_answer(prompt).strip().upper()

#     logger.info(f"Raw routing decision: {decision}")

#     if "TOOL" in decision:
#         return {"route": "tool"}
#     return {"route": "rag"}


@time_it
def tool_node(state: AgentState):
    from src.tools.tool_registry import TOOLS

    logger.info("Executing TOOL")

    tool = TOOLS["finance_tool"]
    data = tool["function"]()

    return {"tool_context": str(data)[:300]}


@time_it
def rag_node(state: AgentState):
    if "rag" not in state["plan"]:
        return {}

    logger.info("Executing RAG")

    docs = retriever.invoke(state["query"])
    context = "\n\n".join([d.page_content[:200] for d in docs[:2]])

    return {"rag_context": context}

    # def llm_node(state: AgentState):
    logger.info("Generating answer")

    prompt = f"""
You are a financial analyst.

Your task:
- Read the context
- Extract ONLY relevant information
- Answer in 2-3 lines

STRICT RULES:
- Do NOT repeat full context
- Do NOT copy text
- Summarize clearly

Context:
{state['context'][:800]}

Question:
{state['query']}

Answer:
"""

    return {"answer": generate_answer(prompt)}


@time_it
def evaluator(state: AgentState):
    logger.info("Evaluating answer quality")

    answer = state["answer"]

    # simple heuristic (fast + works well)
    if len(answer) < 20 or "I don't know" in answer.lower():
        return {"retry": True}

    return {"retry": False}


@time_it
def retry_node(state: AgentState):
    logger.info("Retrying with refined prompt")

    prompt = f"""
The previous answer was weak or incomplete.

Improve it using the data.

Data:
{state.get('tool_context', '')}

Context:
{state.get('rag_context', '')}

Question:
{state['query']}

Give a clear and correct answer.
"""

    return {"answer": generate_answer(prompt)}


def route_plan(state):
    plan = state["plan"]

    if plan == ["tool"]:
        return "tool_only"
    elif plan == ["rag"]:
        return "rag_only"
    else:
        return "tool_then_rag"


builder = StateGraph(AgentState)

builder.add_node("planner", planner)
builder.add_node("tool", tool_node)
builder.add_node("rag", rag_node)
builder.add_node("synth", synthesizer)
builder.add_node("eval", evaluator)
builder.add_node("retry", retry_node)

builder.set_entry_point("planner")

# planner → tool or rag
builder.add_conditional_edges(
    "planner",
    route_plan,
    {"tool_only": "tool", "rag_only": "rag", "tool_then_rag": "tool"},
)

builder.add_edge("tool", "rag")
builder.add_edge("rag", "synth")

# evaluation step
builder.add_edge("synth", "eval")

# retry condition
builder.add_conditional_edges(
    "eval",
    lambda x: "retry" if x["retry"] else "done",
    {"retry": "retry", "done": "__end__"},
)

builder.add_edge("retry", "synth")

graph = builder.compile()
