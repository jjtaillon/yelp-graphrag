import asyncio
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langchain.agents import AgentState
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from nodes_and_edges import conditional_edges_for_orchestrator, orchestrator_system_prompt, retriever_system_prompt, synthesizer_system_prompt
from tools import clarify_user_query


async def main():

   load_dotenv()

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

   # Init Orchestrator Agent
   orchestrator_llm = ChatGoogleGenerativeAI(
      model = "gemini-2.5-flash"
   )
   orchestrator_agent = create_agent(
      model = orchestrator_llm,
      tools = [clarify_user_query],
      system_prompt = orchestrator_system_prompt 
   )

   # Init Retriever Agent
   retriever_llm = ChatGoogleGenerativeAI(
      model = "gemini-2.5-pro"
   )
   retriever_agent = create_agent(
      model = retriever_llm,
      tools = filtered_neo4j_tools,
      system_prompt = retriever_system_prompt 
   )

   # Init Synthesizer Agent
   synthesizer_llm = ChatGoogleGenerativeAI(
      model = "gemini-2.5-pro"
   )
   synthesizer_agent = create_agent(
      model = synthesizer_llm,
      tools = [],
      system_prompt = synthesizer_system_prompt 
   )


   # Init State Graph
   graph = StateGraph(AgentState)

   # Add Nodes
   graph.add_node("orchestrator", orchestrator_agent)
   graph.add_node("retriever", retriever_agent)
   # graph.add_node("synthesizer", synthesizer_agent)

   # Add Edges
   graph.add_edge(START, "orchestrator")
   graph.add_conditional_edges(
      "orchestrator",
      conditional_edges_for_orchestrator,
      {
         "end": END,
         "retriever": "retriever"
      }
   )
   graph.add_edge("retriever", END) # Swap END and synthesizer later
   # graph.add_edge("synthesizer", END)

   # Compile the Graph
   compiled_graph = graph.compile()


   state = {"messages": []}

   print("=" * 70)
   print("Enter your question for LLM (or 'exit')\n")

   while True:
      user_input = input("User: ")
      if user_input.lower().strip() == "exit":
         break

      # Append user's message
      state["messages"].append(HumanMessage(content=user_input))

      # Run the graph async
      result = await compiled_graph.ainvoke(state)

   # Print last AI message
   last_msg = result["messages"][-1]
   if isinstance(last_msg, AIMessage):
      print(f"\nAI: {last_msg.content}")
      print("=" * 70)

      # Update state
      state = result
   
# Driver Code
if __name__ == '__main__':
    asyncio.run(main())