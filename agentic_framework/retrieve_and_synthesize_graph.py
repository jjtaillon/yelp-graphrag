import asyncio
import logging
from typing import List, Sequence
from dotenv import load_dotenv
from langchain.agents import create_agent, AgentState
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import AIMessage, ToolMessage

# Load all env variables
load_dotenv()

# Configure app-level logging early
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("retrieve_and_synthesize_graph")


# TODO: We might still wanna work with a Custom State. Look into what the orchestrator will be passing on
# to the retriever.

# TODO: Test with a dummy orchestrator agent

# TODO: Check if we can work with standard python print instead of logger (or decrease verbosity of logger)

# ┌───────────────────────────────────────────────┐
# │                 SETUP HELPERS                 │
# └───────────────────────────────────────────────┘
# TODO: Check if this can be made Sync
async def setup_mcp_client() -> MultiServerMCPClient:
    """
    Create and return an initialized MCP client.
    Make sure to call `await client.close()` in a `finally` block when done.
    """
    logger.info("Initializing MCP client")
    mcp_client = MultiServerMCPClient(
        {
            "mcp-neo4j-cypher": {
                "url": "http://localhost:8000/api/mcp",
                "transport": "streamable_http",
            }
        }
    )
    # If the client requires explicit connect, do it here. The adapter typically
    # connects lazily on first use, so nothing else is needed.
    return mcp_client


async def get_readonly_tools(mcp_client: MultiServerMCPClient):
    """
    Fetch tools and filter out write Neo4j tools for safety.
    """
    logger.info("Fetching tools from MCP servers")

    # Fetch all tools exposed by MCP Client for Neo4j
    fetched_neo4j_tools = await mcp_client.get_tools()

    # Keep only Read-Only MCP Tools from Neo4j
    filtered_neo4j_tools = [t for t in fetched_neo4j_tools if t.name != "write_neo4j_cypher"]

    logger.info("Tools ready: %s", [t.name for t in filtered_neo4j_tools])
    return filtered_neo4j_tools


def build_retriever_agent(tools):
    """
    Build the retriever agent with a clear system prompt and a single LLM instance.
    """
    # Initialize a System prompt for retriever agent
    system_prompt = (
        "You are a helpful AI Assistant, whose job is to query a Knowledge Graph in Neo4j "
        "and return results in natural language back to the user.\n\n"
        "You have access to following tools from the mcp-neo4j-cypher server:\n"
        '1. "get_neo4j_schema" : View the graph schema\n'
        '2. "read_neo4j_cypher" : Execute Cypher query to read data from the Neo4j Knowledge Graph database.\n\n'
        "You might sometimes get errors from query executions; update your query and retry "
        "until you get a successful response."
    )
    # TODO: Move the tool fetching part here

    # Initialize LLM Model for retriever agent
    retriever_llm_model = ChatGoogleGenerativeAI(model="gemini-2.5-pro")

    # Initialize retriever agent using LLM Model, tools, and sys prompt
    retriever_agent = create_agent(
        model=retriever_llm_model,
        tools=tools,
        system_prompt=system_prompt,
    )

    # Return the initialized agent
    return retriever_agent

# TODO: Create this using create_agent function if necessary
def synthesizer_agent(state: AgentState) -> AgentState:
    """
    TODO:

    Args:
        state (AgentState): _description_

    Returns:
        AgentState: _description_
    """
    # Placeholder for future: take structured data from retriever and produce final NL answer
    return state


def build_graph(retriever_agent):
    """
    TODO:

    Args:
        retriever_agent (_type_): _description_

    Returns:
        _type_: _description_
    """
    # Initialize the Agentic Graph
    graph = StateGraph(AgentState)

    # Add all Nodes
    graph.add_node("retriever", retriever_agent)
    graph.add_node("synthesizer", synthesizer_agent)
    
    # Add all Edges
    graph.add_edge(START, "retriever")
    graph.add_edge("retriever", "synthesizer")
    graph.add_edge("synthesizer", END)
    
    # Compile and return the graph
    return graph.compile()


async def save_graph_png(compiled_graph: StateGraph, out_path: str = "agent_graph.png"):
    """
    TODO:

    Args:
        compiled_graph (_type_): _description_
        out_path (str, optional): _description_. Defaults to "agent_graph.png".
    """
    logger.info(f"Rendering agent graph to {out_path}")

    # Convert the compiled agentic graph into a mermaid chart in PNG format (bytes)
    png_bytes = compiled_graph.get_graph().draw_mermaid_png()

    # Create an Image File using the PNG bytes
    # Offload blocking file I/O using asyncio.to_thread
    await asyncio.to_thread(_write_bytes, out_path, png_bytes)

    logger.info(f"Saved agentic graph to {out_path}")


def _write_bytes(path: str, data: bytes):
    """
    TODO:

    Args:
        path (str): _description_
        data (bytes): _description_
    """
    # Open the file in binary mode as a file pointer f
    with open(path, "wb") as f:

        # Write data bytes to the file pointer f
        f.write(data)


# ┌───────────────────────────────────────────────┐
# │          INTERACTIVE RETRIEVER DRIVER         │
# └───────────────────────────────────────────────┘
# TODO: Use an agent here instead of standalone retriever
async def run_agentic_app(retriever_agent):
    """
    Interactive loop for the agentic app. Uses timeouts, handles cancellation,
    and avoids blocking the event loop.
    """
    logger.info("Retriever CLI started. Type 'exit' or 'quit' to stop.")
    messages: List[BaseMessage] = []

    while True:
        print("\n===== USER_QUERY =====\n")
        # Offload blocking stdin read to a thread
        user_input = await asyncio.to_thread(input, "\nEnter your question: ")
        print("\n===== USER_QUERY =====\n")

        user_input = user_input.strip()
        if user_input.lower() in ["exit", "quit"]:
            break

        # Add the user input to the messages list
        messages.append(HumanMessage(content=user_input))
        try:

            # Invoke the agentic chain here with the messages and get the results
            result = await retriever_agent.ainvoke({"messages": messages})

        # Error Handling and Logging
        except Exception as e:
            logger.exception("Agent invocation failed: %s", e)
            continue

        print("\n===== ANSWER =====\n")
        num_new_messages = len(result["messages"]) - len(messages)
        print_new_messages(result["messages"], num_new_messages)
        print("\n===== ANSWER =====\n")

        # Continue the conversation with updated state
        messages = list(result['messages'])


def print_new_messages(messages: Sequence[BaseMessage], num_new_messages):
    """
    TODO:

    Args:
        messages (Sequence[BaseMessage]): _description_
        num_new_messages (_type_): _description_
    """

    for msg in messages[-num_new_messages:]:

        # If Message is instance of AIMessage
        if isinstance(msg, AIMessage):

            # If AIMessage shows tool_calls attr
            if hasattr(msg, 'tool_calls') and len(msg.tool_calls) != 0:
                
                # Log each tool call details
                for tool_call in msg.tool_calls:
                    logger.info(f"AI: Invoking Tool <{tool_call['name']}> with args: {tool_call['args']}\n")

            # No tool calling, so print AIMessage.content directly
            else:
                logger.info(f"AI: {msg.content}\n")

        # If Message is instance of ToolMessage
        elif isinstance(msg, ToolMessage):
            logger.info(f"Tool <{msg.name}> returned: {msg.content}\n")


# ┌───────────────────────────────────────────────┐
# │                 MAIN FUNCTION                 │
# └───────────────────────────────────────────────┘
async def main():
    """
    Main method that controls the life-cycle of the program. It handles
    the setup, execution, and cleanup.
    """
    # Initialize the Neo4j Cypher MCP Client
    mcp_client = await setup_mcp_client()

    try:

        # Fetch all Read Only Neo4j MCP Tools
        tools = await get_readonly_tools(mcp_client)

        # Build Retriever Agent
        retriever_agent = build_retriever_agent(tools)

        # Build and Compile the Agentic Graph
        compiled_graph = build_graph(retriever_agent)

        # Save the graph visualization asynchronously
        # await save_graph_png(compiled_graph, out_path="agent_graph.png")

        # Run the agentic app
        # TODO: Use the compiled graph here instead of the retriever agent
        await run_agentic_app(retriever_agent)

    except Exception as e:
        logger.error(f"Exception occured while running main function: {e}")
        exit(-1)


    # TODO: This block does not work. Either improve it or remove it
    # finally:
    #     # Ensure resources are cleaned up (network connections, etc.)
    #     try:
    #         await mcp_client.close()
    #     except Exception as e:
    #         logger.error("MCP client close error: %s", e)


# Driver Code
if __name__ == "__main__":
    # Run the Main Function
    asyncio.run(main())