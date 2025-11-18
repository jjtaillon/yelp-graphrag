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
   
   clarification_msg = """
   Your request is not clear. 
   To help you better, please clarify your question.
   
   This model answers questions about resturants in Florida. 
   Please include a reasonable, focused question about resturant cuisine, details, and reviews.
   
   Example: 'Find the best seafood restaurants in Miami with at least 4 stars.'
   """
   
   return clarification_msg


# TODO: Either Finish this method or replace this with an MCP client
@tool
def query_graph_db():
   '''
   This tool searches the Neo4j Yelp Knowledge Graph using a cypher query and retrieves a subgraph of Restaurants
   and their associated Reviews (with Text and Embeddings of the Text).
   '''
   return

# TODO: Might need to add tool for doing vector search as well
