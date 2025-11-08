from agent import *
from langgraph.graph import StateGraph, START, END

# Graph Definition
# ----------------------------------------
graph =  StateGraph(AgentState)

graph.add_node("process", process)

graph.add_edge(START, "process")
graph.add_edge("process", END)

agent = graph.compile()




# Test the Agent
# ----------------------------------------
user_input = input("\nEnter your question for LLM (or 'exit'): ")

while user_input != "exit":
    agent.invoke({
        "messages": [HumanMessage(content=user_input)]
    })
    user_input = input("Enter your question for LLM (or 'exit'): ")
# ----------------------------------------