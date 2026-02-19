import os
import time
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchResults
from langchain.chat_models import init_chat_model

load_dotenv()



llm = init_chat_model(
    model="llama-3.3-70b-versatile",
    model_provider="groq",
    temperature=0
)
#llm_with_tools = llm.bind_tools(tools)
# DuckDuckGo search tool — returns top 5 results
search_tool = DuckDuckGoSearchResults(num_results=5, output_format="list")


def invoke_llm_with_retry(messages, max_retries: int = 4, base_delay: float = 10.0):
    """Invoke the LLM with exponential backoff on 429 / RESOURCE_EXHAUSTED errors."""
    for attempt in range(max_retries):
        try:
            return llm.invoke(messages)
        except Exception as e:
            err = str(e)
            is_rate_limit = "429" in err or "RESOURCE_EXHAUSTED" in err
            if is_rate_limit and attempt < max_retries - 1:
                wait = base_delay * (2 ** attempt)   # 10s, 20s, 40s …
                print(f"[Rate limit] Waiting {wait:.0f}s before retry {attempt + 1}/{max_retries - 1}…")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("LLM call failed after all retries")


def web_search(query: str) -> list[str]:
    """Run a DuckDuckGo search and return a list of snippet strings."""
    try:
        results = search_tool.invoke(query)
        if isinstance(results, list):
            snippets = []
            for r in results:
                if isinstance(r, dict):
                    title = r.get("title", "")
                    snippet = r.get("snippet", r.get("body", ""))
                    link = r.get("link", "")
                    snippets.append(f"**{title}**\n{snippet}\nSource: {link}")
                else:
                    snippets.append(str(r))
            return snippets
        # fallback if returned as string
        return [str(results)]
    except Exception as e:
        return [f"Search error: {str(e)}"]
