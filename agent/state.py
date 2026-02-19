from typing import TypedDict, Annotated
import operator


class ResearchState(TypedDict):
    """State for the research pipeline."""
    topic: str
    search_results: list[str]
    summary: str
    follow_up_questions: list[str]


class QAState(TypedDict):
    """State for the Q&A pipeline."""
    report: str           # full research summary as context
    chat_history: list    # list of {"role": str, "content": str}
    question: str
    answer: str
