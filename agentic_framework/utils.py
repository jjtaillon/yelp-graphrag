from langchain.agents import AgentState
from langchain.messages import AIMessage

# ┌───────────────────────────────────────────────┐
# │                 Agent Prompts                 │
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

retriever_system_prompt = """
You are a helpful AI Assistant, whose job is to query a Knowledge Graph in Neo4j and return results
in natural language back to the user.

You have access to following tools from the mcp-neo4j-cypher server:
1. "get_neo4j_schema" : View the graph schema
2. "read_neo4j_cypher" : Execute Cypher query to read data from the Neo4j Knowledege Graph database.

Use the "get_neo4j_schema" tool and learn the schema of the neo4j knowledge graph first before answering any query.

If you get errors or empty responses from "read_neo4j_cypher" tool based query executions, please change your query and try again.
"""

synthesizer_system_prompt = """
You are a synthesizer agent in a RAG workflow.
Your job is to take the retrieved information from the Knowledge Graph and synthesize it into a coherent, concise answer for the user.

Rules:
- Use the retrieved information to construct your answer.
- The final answer is directly relevant to the user's original question.
- Do not include any tool calls in your response.
- Response should be clear and easy to understand.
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
                    print("Calling retriever")
                    return "retriever"
                elif "answer:" in msg_content['text'].lower():
                    print("Calling end")
                    return "end"

    print("Calling end (Default)")
    # Default: final answer
    return "end"



