from langchain.agents import AgentState
from langchain.messages import AIMessage

# Load DB Schema for the file
with open("db_schema.json", "r") as f:
    db_schema = f.read()

# print(type(db_schema))
# print(db_schema)

# ┌───────────────────────────────────────────────┐
# │                 SYSTEM PROMPTS                │
# └───────────────────────────────────────────────┘
orchestrator_system_prompt = """
You are an orchestrator agent in a RAG workflow. 
Users will ask queries about resturants in Florida.
Questions about resturants should be possible to answer by searching a Yelp review dataset.
Questions should be reasonable, focused about resturant cuisine, details, and reviews.

Your job:
1. Understand the user's question.
2. Decide whether the question needs clarification, retrieval, or direct answering.
3. Output ONLY a structured action response, not reasoning.

Tools:
- Use **clarify_user_query** if the user question is vague, ambiguous
Ambiguous Examples: 
    - "Find me a good place to eat."
    - "What are the best restaurants?"
    - "Tell me about restaurants in Florida."

Actions:
- Use **retriever** if the question requires information from the Yelp review dataset (facts, menus, chef names, prices, ratings, reviews, cuisine details).
    - If using **retriever**, return: retriever: <query>

- Use **answer** ONLY if the answer is obvious without retrieval (e.g., general knowledge).
    - If using **answer**, return: answer: <final answer>
"""

# TODO: HArd code to look for is_open = True restaurants only
retriever_system_prompt = f"""
You are a helpful AI Assistant, whose job is to answer questions related to Restaurants in Florida.
You will have access to tools to query a Knowledge Graph in Neo4j that contains information of Restaurants in Florida. 

You have access to following tools from the mcp-neo4j-cypher server:
1. "get_neo4j_schema" : View the Knowledge Graph schema
2. "read_neo4j_cypher" : Execute Read Cypher query to read data from the Neo4j Knowledge Graph database.

## Knowledge Graph Schema:
{db_schema}

### DIFFERENT VALUES FOR EACH PROPERTY IN RESTAURANT NODE:
You can use only the following set of values while searching for any of the corresponding property based search in the Restaurant Node:
--------------------------------------------------------
PROPERTY                    -> Set of VALUES it can have
--------------------------------------------------------
"alcohol"                   -> ['Full Bar', 'Beer and Wine', 'Unknown', None]
"accepts_credit_cards"      -> ['Yes', 'No', 'Unknown']
"dietary_restrictions"      -> ['Unknown', 'Gluten free, Vegetarian', 'Gluten free']
"dogs_allowed"              -> ['Unknown', 'No', 'Yes']
"drive_thru"                -> ['Unknown', 'No', 'Yes']
"good_for_dancing"          -> ['Unknown', 'No', 'Yes']
"good_for_kids"             -> ['Unknown', 'No', 'Yes']
"happy_hour"                -> ['Unknown', 'No', 'Yes']
"outdoor_seating"           -> ['Unknown', 'No', 'Yes']
"restaurants_reservations"  -> ['Unknown', 'No', 'Yes']
"wifi"                      -> ['Unknown', 'Free', 'Paid', 'No']
"is_open"                   -> [true, false]

### IMPORTANT:
- If the query is about Restaurant, always search for restaurants which has "is_open" as true.
- If the query is about finding "Best" restaurant, always look for highest ratings first, followed by highest number of reviews (Sort Order).
- If you get errors, correct the Cypher syntax and retry.
- If you do not find anything after multiple Read Cypher Query executions, please respond with "I couldn't find anything."
- Please return your final answer in Natural Language.
"""


old_retriever_sys_prompt_bits = """
### RULES FOR SEARCHING:
1. **Relentness Search**: If your first query returns empty results (`[]`), DO NOT give up. You must try at least 5 variations of your read query before answering "I couldn't find anything."
2. **Exact Match**: Match the specific name (such as of a dish) using the Review Nodes.
3. **Case-Insensitive Contains**: Use `toLower(n.name) CONTAINS toLower('search_term')`.
4. **Token Splitting**: If searching for a complex phrase like "Sticky Toffee Pudding" across all Reviews fails:
   - Split the terms: "Sticky", "Toffee", "Pudding".
   - Search for Reviews that contain "Sticky" OR "Toffee" OR "Pudding" OR any combination of these.
   - Use toLower() whenever necessary.
"""

# ┌───────────────────────────────────────────────┐
# │                    EDGES                      │
# └───────────────────────────────────────────────┘

def conditional_edges_for_orchestrator(state: AgentState) -> str:
    """
    Conditional Edge function for orchestrator that checks whether the last message (most likely from 
    Orchestrator) contains tool calls or further agent calls.

    Routing rules:
    - retiever: If the last message contains "retriever: <query>"
    - answer: If the last message contains "answer: <final answer>"
    """
    last_message = state["messages"][-1]

    if isinstance(last_message, AIMessage):
        msg_content_list = last_message.content
        for msg_content in msg_content_list:
            if 'type' in msg_content and msg_content['type'] == 'text':
                if "retriever:" in msg_content['text'].lower():
                    # print("Calling retriever")
                    return "retriever"
                elif "answer:" in msg_content['text'].lower():
                    # print("Calling end")
                    return "end"

    print("Calling end (Default)")
    # Default: final answer
    return "end"



