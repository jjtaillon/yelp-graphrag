from langchain_core.messages import AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from agent_state import AgentState
from tools import clarify_user_query, query_graph_db
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv
from langchain.agents import create_agent


# Load all env variables
load_dotenv()

# ┌───────────────────────────────────────────────┐
# │                 Agent Prompts                 │
# └───────────────────────────────────────────────┘
orchestrator_system_prompt = """
You are an orchestrator agent in a RAG workflow. 
Users will ask queries about resturants in Florida.
Questions about resturants should be possible to answer by searching a Yelp review dataset.
Questions should be reasonable, focused questions about resturant cuisine, details, and reviews.

Your job:
1. Understand the user's question.
2. Decide whether the question needs clarification, retrieval, or direct answering.
3. Output ONLY a structured action response, not reasoning.

Allowed actions:
- Use **clarify** if the user question is vague, ambiguous, or does not mention a restaurant, location, cuisine, or review criteria.
- Use **retriever** if the question requires information from the Yelp review dataset (facts, menus, chef names, prices, ratings, reviews, cuisine details).
- Use **answer** ONLY if the answer is obvious without retrieval (e.g., general common-sense knowledge).
"""

retriever_system_prompt = """
You are a helpful AI Assistant, whose job is to query a Knowledge Graph in Neo4j and return results
in natural language back to the user.

You have access to following tools from the mcp-neo4j-cypher server:
1. "get_neo4j_schema" : View the graph schema
2. "read_neo4j_cypher" : Execute Cypher query to read data from the Neo4j Knowledege Graph database.

You might sometimes get errors from query executions, so you have to change your query and re-execute 
them until you get a successful response.
"""


# ┌───────────────────────────────────────────────┐
# │             LLMS & EMBEDDING MODEL            │
# └───────────────────────────────────────────────┘

# Init Orchestrator Agent
orchestrator_llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash"
)
orchestrator_agent = create_agent(
    model = orchestrator_llm,
    tools = [clarify_user_query],
    system_prompt = orchestrator_system_prompt 
)

# Init Retriever Agent
retriever_llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-pro"
)
retriever_agent = create_agent(
    model = retriever_llm,
    # tools = filtered_neo4j_tools,
    system_prompt = retriever_system_prompt 
)

# Init Synthesizer Agent
synthesizer_llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-pro"
)
synthesizer_agent = create_agent(
    model = synthesizer_llm,
    # tools = [],
    system_prompt = retriever_system_prompt 
)

# Init Embedding Model
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


# ┌───────────────────────────────────────────────┐
# │                  AGENT NODES                  │
# └───────────────────────────────────────────────┘


async def orchestrator(state: AgentState) -> AgentState:
    """
    Node function that represents logic for Orchestrator Agent.
    """    
    messages = state["messages"]
    
    response = await orchestrator_agent.ainvoke(messages)
    state["messages"].append(AIMessage(content=response))

    return state


async def retriever(state: AgentState) -> AgentState:
    pass


async def synthesizer(state: AgentState) -> AgentState:
    """
    Node function that represents logic for Synthesizer Agent.
    """
    return


# ┌───────────────────────────────────────────────┐
# │                   TOOL NODES                  │
# └───────────────────────────────────────────────┘
orchestrator_tool_node = ToolNode(tools = [clarify_user_query])
# retriever_tool_node = ToolNode(tools = [query_graph_db])


# ┌───────────────────────────────────────────────┐
# │                    EDGES                      │
# └───────────────────────────────────────────────┘
# TODO: Improve this if needed, while implementing Orchestrator
def conditional_edges_for_orchestrator(state: AgentState) -> str:
    """
    Conditional Edge function for orchestrator that checks whether the last message (most likely from 
    Orchestrator) contains tool calls or further agent calls.

    Routing rules:
      1) If the Orchestrator called clarify_user_query -> 'orchestrator_tools'
      2) Else if Orchestrator decided to retrieve -> 'retriever agent'
      3) Else -> 'end' (final answer)
    """
    last_message = state["messages"][-1]

    # Grab tool calls
    tool_calls = getattr(last_message, "tool_calls", []) or last_message.additional_kwargs.get("tool_calls", [])

    for tc in tool_calls:
        name = (tc.get("name") or "").lower()
        if name == "clarify_user_query":
            return "orchestrator_tools"
        
        elif name == "retriever_tool":  # Name of your retrieval tool
            return "retriever"

    # Default: final answer
    return "end"



