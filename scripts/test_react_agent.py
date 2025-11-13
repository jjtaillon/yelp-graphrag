from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, ToolMessage, SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

# Load env variables
load_dotenv()

# class to define state for the Agent
class AgentState(TypedDict):
    # The add_messages in the end automatically helps in appending new messages
    messages: Annotated[Sequence[BaseMessage], add_messages]


# Tool Functions
# ------------------------------------
@tool
def add(a: int, b: int):
    '''
    This is an addition function that adds 2 numbers together
    '''
    return a + b

@tool
def subtract(a: int, b: int):
    '''
    This is a subtraction function that subtracts b from a
    '''
    return a - b

@tool
def multiply(a: int, b: int):
    '''
    This is a multiplication function that multiplies a and b
    '''
    return a * b

tools = [add, subtract, multiply]
# ------------------------------------


# Model Definition (along with binding all tools)
model = ChatGoogleGenerativeAI(model = "gemini-2.5-flash").bind_tools(tools)

# Defining System Prompt
system_prompt = SystemMessage(
    content="You are my AI assistant, please answer my query to the best of your ability."
)


# Node functions
# ------------------------------------
def model_call(state: AgentState) -> AgentState:
    '''
    This node function calls LLM with the System Prompt and Human Prompt.
    '''
    # Append current messages in the state to the system prompt and call LLM
    response = model.invoke([system_prompt] + state["messages"])

    # Return the model response as an AgentState
    # This will be automatically added to the list of messages in the State
    return {"messages": response}


def should_continue(state: AgentState) -> str:
    '''
    This function determines the conditional edge to follow.
    '''
    # Extract the last message from the state messages
    last_message = state["messages"][-1]

    # If the last message does not have any tool calls
    if not last_message.tool_calls:
        # Return "end" edge
        return "end"
    else:
        # Return "continue" edge
        return "continue"
# ------------------------------------


# Graph Definition
# ------------------------------------
# Init the Graph
graph = StateGraph(AgentState)

# Add Nodes
graph.add_node("our_agent", model_call)
graph.add_node("tools", ToolNode(tools = tools))

# Add Edges
graph.add_edge(START, "our_agent")
graph.add_conditional_edges(
    "our_agent",
    should_continue,
    {
        "continue": "tools",
        "end": END
    }
)
graph.add_edge("tools", "our_agent")

# Compile the graph
app = graph.compile()
# ------------------------------------

# Helper Functions
# ------------------------------------
def print_stream(stream):
    '''
    Helper method to print the messages after every node execution in the graph.
    It follows the stream based mechanism.
    '''
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()
# ------------------------------------

# Driver Code
# ------------------------------------
inputs = {"messages": [HumanMessage(content = "Add 40 and 12 and then multiply the result by 6. Also tell me a joke please.")]}
print_stream(app.stream(inputs, stream_mode="values"))
# ------------------------------------