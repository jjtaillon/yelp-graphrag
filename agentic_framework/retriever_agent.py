from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI


# TODO: Write a good system prompt
system_prompt = """
You are a helpful AI Assistant, whose job is to query a Knowledge Graph in Neo4j. 
You have access to tools from the mcp-neo4j-cypher server.
"""

# Init Retriever LLM (Good at Coding Model)
retriever_llm_model = ChatGoogleGenerativeAI(
    model = "gemini-2.5-pro"
)

