import asyncio
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import AIMessage, HumanMessage
from langchain.agents import AgentState
from nodes_and_edges import *

# ┌───────────────────────────────────────────────┐
# │                GRAPH DEFINITION               │
# └───────────────────────────────────────────────┘
# Init State Graph
graph = StateGraph(AgentState)

# Add Nodes
graph.add_node("orchestrator", orchestrator)
graph.add_node("orchestrator_tools", orchestrator_tool_node)
graph.add_node("retriever", retriever)
# graph.add_node("retriever_tools", retriever_tool_node) # TODO: Assuming Tool Call will be internally implemented by retriever
graph.add_node("synthesizer", synthesizer)

# Add Edges
graph.add_edge(START, "orchestrator")
graph.add_conditional_edges(
    "orchestrator",
    conditional_edges_for_orchestrator,
    {
        "end": END,
        "orchestrator_tools": "orchestrator_tools",
        "retriever": "retriever"
    }
)
graph.add_edge("orchestrator_tools", "orchestrator")
graph.add_edge("retriever", "synthesizer")
graph.add_edge("synthesizer", END)

# Compile the Graph
compiled_graph = graph.compile()

# ┌───────────────────────────────────────────────┐
# │                VISUALIZE GRAPH                │
# └───────────────────────────────────────────────┘
# Print the graph
# from PIL import Image
# import io
# image = Image.open(io.BytesIO(compiled_graph.get_graph().draw_mermaid_png()))
# image.show()

# Save the Graph as a Mermaid PNG
# out_path = "agent_graph.png"
# with open(out_path, "wb") as f:
#     f.write(compiled_graph.get_graph().draw_mermaid_png())
# print(f"Saved agentic graph to {out_path}")



# ┌───────────────────────────────────────────────┐
# │                  DRIVER CODE                  │
# └───────────────────────────────────────────────┘

async def main():
    state = {
        "messages": [],
        "current_query": "",
        "decision": ""
    }

    print("=" * 70)
    print("Enter your question for LLM (or 'exit')\n")

    while True:
        user_input = input("User: ")
        if user_input.lower().strip() == "exit":
            break

        # Append user's message
        state["messages"].append(HumanMessage(content=user_input))
        state["current_query"] = user_input

        # Run the graph async
        result = await compiled_graph.ainvoke(state)

        # Print last AI message
        ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
        if ai_messages:
            print(f"\nAI: {ai_messages[-1].content}")
            print("=" * 70)

        # Update state
        state = result

asyncio.run(main())