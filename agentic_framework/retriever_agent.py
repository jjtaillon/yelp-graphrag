import asyncio
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from typing import List
from

# Load all env variables
load_dotenv()

# TODO: Modularize the code in a better fashion, instead of a single monolithic method

# TODO: Add a Custom State for Short-Term Memory

# TODO: Add another agent which can sythesize a natural language response

# TODO: Either disable or reduce verbosity of the retry mechanism of the agent

async def main():

    # Initialize MCP Client
    mcp_client = MultiServerMCPClient(
        {
            "mcp-neo4j-cypher": {
                "url": "http://localhost:8000/api/mcp",
                "transport": "streamable_http"
            }
        }
    )

    # Fetch all the tools
    fetched_neo4j_tools = await mcp_client.get_tools()
    
    # Get rid of the 'write_neo4j_cypher' tool
    filtered_neo4j_tools = []
    for tool in fetched_neo4j_tools:
        if tool.name != 'write_neo4j_cypher':
            filtered_neo4j_tools.append(tool)


    # TODO: Write a good system prompt
    system_prompt = """
    You are a helpful AI Assistant, whose job is to query a Knowledge Graph in Neo4j and return results
    in natural language back to the user.

    You have access to following tools from the mcp-neo4j-cypher server:
    1. "get_neo4j_schema" : View the graph schema
    2. "read_neo4j_cypher" : Execute Cypher query to read data from the Neo4j Knowledege Graph database.

    You might sometimes get errors from query executions, so you have to change your query and re-execute 
    them until you get a successful response.
    """

    # Init Retriever LLM (using Good at Coding LLM Model)
    retriever_llm_model = ChatGoogleGenerativeAI(
        model = "gemini-2.5-pro"
    )

    # Init Retriever Agent
    retriever_agent = create_agent(
        # Adding the Retriever LLM Model
        model = retriever_llm_model,

        # Adding Neo4j Read-Only Tools
        tools = filtered_neo4j_tools,

        # Adding System Prompt
        # system_prompt = "You are a helpful AI Assistant. Please answer my questions according to best of your abilities."
        system_prompt = system_prompt 
    )

    # TODO: Adding logging for all tool calls


    # TODO: Create another agent (non-AI) that gets the output of retriever agent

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
    # │         DRIVER CODE FOR RETRIEVER ONLY        │
    # └───────────────────────────────────────────────┘
    # print("\n ===== RETRIEVER STARTED =====")
    # messages = []
    # while True:
    #     user_input = input("\nEnter your question: ")
    #     if user_input.lower() in ['exit', 'quit']:
    #         break

    #     messages.append(HumanMessage(content = user_input))

    #     result = await retriever_agent.ainvoke({'messages': messages})

    #     print("\n===== ANSWER =====\n")
    #     # TODO: Improve logging over here
    #     print(result['messages'][-1].content)
    #     print("\n===== ANSWER =====\n")

    #     messages = list(result['messages'])

    # print("\n ===== RETRIEVER FINISHED =====")



def print_new_messages(messages: List, ):
    """
    TODO:
    """

    # TODO: If message is an AIMessage with text

    # TODO: If message is an AIMessage with tool call

    # TODO: If message is a ToolMessage



# Driver Code
if __name__ == '__main__':
    asyncio.run(main())