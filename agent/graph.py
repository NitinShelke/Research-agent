from langgraph.graph import StateGraph, END, START
from langchain_core.messages import HumanMessage, SystemMessage

from agent.state import ResearchState, QAState
from agent.tools import llm, web_search, invoke_llm_with_retry


# ─────────────────────────────────────────────
# Research Graph Nodes
# ─────────────────────────────────────────────

def search_node(state: ResearchState) -> dict:
    """Search the web for the topic."""
    topic = state["topic"]
    results = web_search(topic)
    return {"search_results": results}


def summarize_node(state: ResearchState) -> dict:
    """Summarise the search results using Gemini."""
    topic = state["topic"]
    results = state["search_results"]
    context = "\n\n".join(results)

    prompt = f"""You are an expert research analyst. Based on the following web search results about "{topic}", 
write a comprehensive, well-structured research report.

Format your response with clear sections:
- **Overview**: A high-level summary (2-3 sentences)
- **Key Findings**: The most important facts and insights (bullet points)
- **Details**: A deeper analysis in 2-3 paragraphs
- **Current Developments**: Latest trends or news
- **Conclusion**: A brief wrap-up

Search Results:
{context}

Write the report now:"""

    response = llm.invoke([HumanMessage(content=prompt)])
    return {"summary": response.content}


def followup_node(state: ResearchState) -> dict:
    """Generate follow-up questions using Gemini."""
    topic = state["topic"]
    summary = state["summary"]

    prompt = f"""Based on this research report about "{topic}", generate exactly 5 insightful follow-up questions 
that a researcher might want to explore next.

Report:
{summary}

Return ONLY the 5 questions as a numbered list (1. ... 2. ... etc.), nothing else."""

    response = invoke_llm_with_retry([HumanMessage(content=prompt)])
    # Parse numbered list into individual questions
    lines = response.content.strip().split("\n")
    questions = []
    for line in lines:
        line = line.strip()
        if line and line[0].isdigit():
            # Remove leading "1. " etc.
            q = line.split(".", 1)[-1].strip()
            if q:
                questions.append(q)
    return {"follow_up_questions": questions[:5]}


# ─────────────────────────────────────────────
# Q&A Graph Nodes
# ─────────────────────────────────────────────

def qa_node(state: QAState) -> dict:
    """Answer a user question using the research report as context."""
    report = state["report"]
    question = state["question"]
    chat_history = state.get("chat_history", [])

    # Build message list
    messages = [
        SystemMessage(content=f"""You are a helpful research assistant. You have access to a research report.
Answer the user's questions based PRIMARILY on the report content.
If the report doesn't cover something, say so and offer what you know.

--- RESEARCH REPORT ---
{report}
--- END REPORT ---""")
    ]

    # Add chat history for continuity
    for msg in chat_history:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            from langchain_core.messages import AIMessage
            messages.append(AIMessage(content=msg["content"]))

    # Add current question
    messages.append(HumanMessage(content=question))

    response = invoke_llm_with_retry(messages)
    return {"answer": response.content}


# ─────────────────────────────────────────────
# Graph Builders
# ─────────────────────────────────────────────

def build_research_graph():
    """Build and compile the research pipeline graph."""
    graph = StateGraph(ResearchState)
    graph.add_node("search_node", search_node)
    graph.add_node("summarize_node", summarize_node)
    graph.add_node("followup_node", followup_node)

    graph.add_edge(START, "search_node")
    graph.add_edge("search_node", "summarize_node")
    graph.add_edge("summarize_node", "followup_node")
    graph.add_edge("followup_node", END)

    return graph.compile()


def build_qa_graph():
    """Build and compile the Q&A graph."""
    graph = StateGraph(QAState)
    graph.add_node("qa_node", qa_node)

    graph.add_edge(START, "qa_node")
    graph.add_edge("qa_node", END)

    return graph.compile()


# Pre-compile graphs at import time
research_graph = build_research_graph()
qa_graph = build_qa_graph()
