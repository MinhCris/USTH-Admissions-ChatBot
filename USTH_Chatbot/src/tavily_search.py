import os
import requests
from typing import List, Dict, Any
from dotenv import load_dotenv
import logging

load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from tavily import TavilyClient

def perform_online_search(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """
    Perform online search using Tavily
    
    Args:
        query: Search query
        max_results: Maximum number of results
        
    Returns:
        List of search results or empty list if search fails
    """
    try:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            logger.error("TAVILY_API_KEY not found in environment variables")
            return []
        
        tavily_client = TavilyClient(api_key=api_key)
        
        # Add USTH context to the query for better results
        enhanced_query = f"University of Science and Technology of Hanoi USTH {query}"
        logger.info(f"Enhanced USTH search query: {enhanced_query}")
        
        # Perform the search
        response = tavily_client.search(
            query=enhanced_query,
            search_depth="advanced",
            max_results=max_results
        )
        print(hasattr(response, 'results'))
        # Extract results from the response
        results = []
        if response['results']:
            results = response['results']
            
            logger.info(f"Online search successful: found {len(results)} results")
        else:
            logger.info("Online search completed but no results found")
        
        return results
        
    except Exception as e:
        logger.error(f"Error in perform_online_search: {str(e)}")
        return []
    
if __name__ == "__main__":
    from tavily import TavilyClient

    tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    # response = tavily_client.search("USTH thanh lap nam bao nhieu?")
    response = perform_online_search("USTH thanh lap nam bao nhieu?")

    print(response)
    # perform_online_search("USTH thanh lap nam bao nhieu")