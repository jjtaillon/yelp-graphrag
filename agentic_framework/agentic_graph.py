from agent import *
from langgraph.graph import StateGraph, START, END
from agent_tools import *

# Graph Definition
graph =  StateGraph(AgentState)

# Add nodes
graph.add_node("update_query", update_query)
graph.add_node("make_query_decision", make_query_decision)
graph.add_node("update_user_query", update_user_query)
graph.add_node("answer_with_prior_knowledge", answer_with_prior_knowledge)
graph.add_node("ask_for_more_info", ask_for_more_info)

# Define edges
graph.add_edge(START, "update_query")
graph.add_edge("update_query", "make_query_decision")
graph.add_edge("make_query_decision", "update_user_query", condition=lambda s: s.get("decision") == "refine_query")
graph.add_edge("make_query_decision", "answer_with_prior_knowledge", condition=lambda s: s.get("decision") == "prior_knowledege")
graph.add_edge("make_query_decision", "ask_for_more_info", condition=lambda s: s.get("decision") == "more_info")
graph.add_edge("make_query_decision", END, condition=lambda s: s.get("decision") == "knowledge_base")
graph.add_edge("END", END)

rag_agent = graph.compile()




# Initialize conversation state
state = {
    "messages": [],
    "current_query": ""
}

print("=" * 70)
print("Enter your question for LLM (or 'exit')\n")
user_input = input("User: ")

while user_input.lower().strip() != "exit":
    # Append the user's message to conversation
    state["messages"].append(HumanMessage(content=user_input))
    state["current_query"] = user_input

    # Run the graph
    result = rag_agent.invoke(state)

    # Print the last AI response if available
    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
    if ai_messages:
        print(f"\nAI: {ai_messages[-1].content}")
        print("=" * 70)

    # Update state (to preserve chat history)
    state = result

    user_input = input("User: ")