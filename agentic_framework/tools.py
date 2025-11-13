from langchain.tools import tool

# ┌───────────────────────────────────────────────┐
# │                TOOL DEFINITIONS               │
# └───────────────────────────────────────────────┘
@tool
def clarify_user_query(clarification_msg: str) -> str:
   '''
   This tool prompts user to clarify ambiguity in the original query that the user provided.
   '''
   # TODO: Add a well formatted msg that asks user to provide a minimum set of info (location, category, etc.)
   # TODO: [FUTURE ENHANCEMENT] Add validation logic for user input
   clarified_user_query = input(f"{clarification_msg}\nPlease clarify")
   return f"User: Here is the {clarified_user_query}"


# TODO: Either Finish this method or replace this with an MCP client
@tool
def query_graph_db():
   '''
   This tool searches the Neo4j Yelp Knowledge Graph using a cypher query and retrieves a subgraph of Restaurants
   and their associated Reviews (with Text and Embeddings of the Text).
   '''
   return


# TODO: Might need to add tool for doing vector search as well

# List of all Tools
# tools = [clarify_user_query, query_graph_db]