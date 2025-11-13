from agent import *
from langchain.tools import tool

@tool
def update_user_query(state: AgentState):
   query = state["current_query"]
   prompt = f"""
   We have a RAG pipeline for resturant Yelp reviews in Florida
   Given the following query, improve and clarify it for this task

   Query:
   {query}
   """
   response = llm.invoke(prompt)
   state["messages"].append(AIMessage(content=response.content))
   return state

@tool
def answer_with_prior_knowledge(state: AgentState):
   query = state["current_query"]
   response = llm.invoke(query)
   state["messages"].append(AIMessage(content=response.content))
   return state

@tool
def ask_for_more_info(state: AgentState):
   query = state["current_query"]
   prompt = f"""
   We have a RAG pipeline for resturant Yelp reviews in Florida
   Given the following query, what information are we missing in order to make the search feasable?
   Create a question that asks the user for this information.

   Query: {query}
   """
   response = llm.invoke(prompt)
   state["messages"].append(AIMessage(content=response.content))
   return state


@tool
def update_query(state: AgentState):
    query = state["messages"][-1].content if state["messages"] else ""
    state["current_query"] = query
    return state


# ┌───────────────────────────────────────────────┐
# │                TOOL DEFINITIONS               │
# └───────────────────────────────────────────────┘