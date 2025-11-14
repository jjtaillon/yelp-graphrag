from langchain_core.messages import AIMessage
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
def orchestrator(state: AgentState) -> AgentState:
    """
    Node function that represents logic for Orchestrator Agent.
    """
    # TODO: Implement ReAct Prompting 
    # TODO: Call orchestrator_llm with state["messages"]
    # TODO: Add a System Prompt
    # TODO: Figure out how to update the decision and current_query in the AgentState
    return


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



