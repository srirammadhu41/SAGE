from tavily import TavilyClient
from config.config import TAVILY_API_KEY

def get_web_search_results(query: str):
    """
    Performs a web search using Tavily and returns the results.
    """
    if not TAVILY_API_KEY:
        return "Tavily API key not found. Please set it in your .env file."

    try:
        tavily = TavilyClient(api_key=TAVILY_API_KEY)
        response = tavily.search(query=query, search_depth="basic")
        
        # Extracting and formatting the context from the search results
        context = "\n\n".join([res["content"] for res in response["results"]])
        print(response["results"])
        return context
    except Exception as e:
        return f"Error performing web search: {e}"