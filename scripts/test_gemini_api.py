from typing import TypedDict, List
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

# Load all env variables
load_dotenv()

# Definition of the State of the Graph
class AgentState(TypedDict):
    messages: List[HumanMessage]


llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash"
)

# Node Functions
# ----------------------------------------
def process(state: AgentState) -> AgentState:
    '''
    Queries the LLM with the list of HumanMessages
    '''
    response = llm.invoke(state["messages"])
    print(f"\nAI: {response.content}")
    print('=' * 50)
    return state
# ----------------------------------------


# Graph Definition
# ----------------------------------------
graph =  StateGraph(AgentState)

graph.add_node("process", process)

graph.add_edge(START, "process")
graph.add_edge("process", END)

agent = graph.compile()

# Print the graph
# from PIL import Image
# import io
# image = Image.open(io.BytesIO(agent.get_graph().draw_mermaid_png()))
# image.show()
# print("Displaying the Agentic Graph...")

out_path = "agent_graph.png"
with open(out_path, "wb") as f:
    f.write(agent.get_graph().draw_mermaid_png())
print(f"Saved agentic graph to {out_path}")
# ----------------------------------------


# Test the Agent
# ----------------------------------------
user_input = input("\nEnter your question for LLM (or 'exit'): ")

while user_input != "exit":
    agent.invoke({
        "messages": [HumanMessage(content=user_input)]
    })
    user_input = input("Enter your question for LLM (or 'exit'): ")
# ----------------------------------------