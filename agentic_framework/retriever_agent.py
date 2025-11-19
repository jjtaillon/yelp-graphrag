from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI


# TODO: Write a good system prompt
system_prompt = """
You are a helpful AI Assistant, whose job is to query a Knowledge Graph in Neo4j and return results
in natural language back to the user.
You have access to following tools from the mcp-neo4j-cypher server:
1. "get_neo4j_schema" : View the graph schema
2. "read_neo4j_cypher" : Execute Cypher query to read data from the database.

You might sometimes get errors from query executions
"""

# Init Retriever LLM (Good at Coding Model)
retriever_llm_model = ChatGoogleGenerativeAI(
    model = "gemini-2.5-pro"
)

