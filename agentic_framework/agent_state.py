from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage
from operator import add as add_messages

# ┌───────────────────────────────────────────────┐
# │            AGENTIC STATE DEFINITION           │
# └───────────────────────────────────────────────┘
class AgentState(TypedDict):
    """
    State Definition for Agentic GraphRAG for Yelp Dataset Graph.
    """
    # messages: sequence of LangChain BaseMessage (chat/history messages).
    # Annotated attaches metadata (operator.add) that indicates how to merge
    # two message sequences (e.g., when combining agent states). This metadata
    # is read by state-merging code (such as Langgraph or custom merge logic)
    # to perform concatenation instead of replacement.
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # TODO: Do we need following two, since current_query is messages[-1] and decision will be modeled 
    # (and logged) by Conditional Edge Functions? 

    # current_query: the normalized/working query the agent is using now
    current_query: str

    # decision: agent's most recent decision or action (can be used for routing)
    decision: str