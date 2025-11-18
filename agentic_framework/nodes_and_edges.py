from langchain_core.messages import AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from agent_state import AgentState
from tools import clarify_user_query, query_graph_db
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv

# Load all env variables
load_dotenv()

# ┌───────────────────────────────────────────────┐
# │             LLMS & EMBEDDING MODEL            │
# └───────────────────────────────────────────────┘
# Init LLMs
# Init Orchestrator LLM (Fast Thinking Model)
orchestrator_llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash"
)

# Bind clarify_user_query tool to the Orchestrator's LLM
orchestrator_llm = orchestrator_llm.bind_tools([clarify_user_query])

# Init Retriever LLM (Good at Coding Model)
retriever_llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-pro"
)

# Bind query_graph_db tool to the Retriever's LLM
retriever_llm = retriever_llm.bind_tools([query_graph_db])

# Init Sythesizer LLM (Good at Combining text)
synthesizer_llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-pro"
)

# Init Embedding Model
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


# ┌───────────────────────────────────────────────┐
# │                  AGENT NODES                  │
# └───────────────────────────────────────────────┘

orchestrator_prompt = """
You are an orchestrator agent in a RAG workflow. 
Users will ask queries about resturants in Florida.
Questions about resturants should be possible to answer by searching a Yelp review dataset.
Questions should be reasonable, focused questions about resturant cuisine, details, and reviews.

Your job:
- Understand the user's query.
- Decide if query clarification is needed.
- Decide if retrieval from vector knowledgebase is required.
- Or answer directly if you already have enough context.

Allowed actions:
- "clarify" → Ask user to clarify via the clarify_user_query tool.
- "retrieve" → Send the query to the retriever agent.
- "answer" → Directly provide the answer.

Use the following structure in reasoning:

Thought: (your reasoning steps)
Action: (one of: clarify_user_query | retrieve | answer)
Action Input: (query text sent to next step)

If Action is "answer", then provide a direct answer:
Direct Answer: (your final response to the user)

Do NOT reveal the Thought steps to the user. They are internal reasoning.
Return only the structured Action + Action Input OR a Direct Answer.

"""

def orchestrator(state: AgentState) -> AgentState:
    """
    Node function that represents logic for Orchestrator Agent.
    """    
    messages = [
        SystemMessage(content=orchestrator_prompt),
        *state["messages"]
    ]
    
    response = orchestrator_llm.invoke(messages)
    output = response.content
    
    decision = None
    current_query = None
    direct_answer = None

    # Extract decision, current_query, and final answer
    if "Action:" in output: 
        line = output.split("Action:", 1)[1].split("\n")[0].strip()
        decision = line
        
    if "Action Input" in output:
        current_query = output.split("Action Input:",1)[1].strip()
    
    if "Direct Answer:" in output:
        direct_answer = output.split("Direct Answer:",1)[1].strip()
        decision = "answer"
    
    # Update agent state
    state["decision"] = decision
    state["current_query"] = current_query
    state["messages"].append(response)
    
    # If direct answer, append answer message
    if decision == "answer" and direct_answer:
        state["messages"].append(AIMessage(content=direct_answer))

    return state


# TODO: Check if this is needed if we are setting up MCP Client
def retriever(state: AgentState) -> AgentState:
    """
    Node function that represents logic for Retriever Agent.
    """
    return


def synthesizer(state: AgentState) -> AgentState:
    """
    Node function that represents logic for Synthesizer Agent.
    """
    return


# ┌───────────────────────────────────────────────┐
# │                   TOOL NODES                  │
# └───────────────────────────────────────────────┘
orchestrator_tool_node = ToolNode(tools = [clarify_user_query])
retriever_tool_node = ToolNode(tools = [query_graph_db])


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
      2) Else if Orchestrator decided to retrieve -> 'retriever'
      3) Else -> 'end' (final answer)
    Assumes Orchestrator sets state['current_query'] and state['decision'] in its node return.
    """
    last_message = state["messages"][-1]

    # 1) If tool call present for clarification, execute the tool
    if isinstance(last_message, AIMessage):
        tool_calls = getattr(last_message, "tool_calls", None) or []
        for tc in tool_calls:
            if (tc.get("name") or "").lower() == "clarify_user_query":
                return "orchestrator_tools"

    # 2) Otherwise, rely on explicit decision placed in AgentState by the Orchestrator node
    decision = (state.get("decision") or "").strip().lower()
    if decision in {"retrieve", "retriever"}:
        return "retriever"
    if decision == "clarify":
        # Safety: if the model decided clarify but didn't issue a tool-call, still route to tools
        return "orchestrator_tools"

    # 3) Default: treat as final answer
    return "end"



