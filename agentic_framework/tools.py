from langchain.tools import tool

# ┌───────────────────────────────────────────────┐
# │                TOOL DEFINITIONS               │
# └───────────────────────────────────────────────┘
@tool
def clarify_user_query(clarification_msg: str) -> str:
   '''
   This tool prompts user to clarify ambiguity in the original query that the user provided.
   '''
   
   clarification_msg = """
   Your request is not clear. 
   To help you better, please clarify your question.
   
   This model answers questions about resturants in Florida. 
   Please include a reasonable, focused question about resturant cuisine, details, and reviews.
   
   Example: 'Find the best seafood restaurants in Miami with at least 4 stars.'
   """

   updated_query = input(clarification_msg + "\nUser Clarification: ")

   return updated_query