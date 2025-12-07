import asyncio
from dotenv import load_dotenv
from langchain.agents import create_agent, AgentState
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langchain_mcp_adapters.client import MultiServerMCPClient
from utils import (
    conditional_edges_for_orchestrator, 
    orchestrator_system_prompt, 
    retriever_system_prompt
)
from typing import Sequence, List
from langchain.tools import tool


load_dotenv()


# ┌───────────────────────────────────────────────┐
# │                TOOL DEFINITIONS               │
# └───────────────────────────────────────────────┘
@tool
def clarify_user_query(clarification_msg: str) -> str:
   '''
   This tool prompts user to clarify ambiguity in the original query that the user provided.
   '''
   
   clarification_msg = """
   Your request is not clear. 
   To help you better, please clarify your question.
   
   This model answers questions about resturants in Florida. 
   Please include a reasonable, focused question about resturant cuisine, details, and reviews.
   
   Example: 'Find the best seafood restaurants in Miami with at least 4 stars.'
   """

   updated_query = input(clarification_msg + "\nUser Clarification: ")

   return updated_query


# ┌───────────────────────────────────────────────┐
# │                  HELPER METHODS               │
# └───────────────────────────────────────────────┘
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
               print(f"AI: Invoking Tool <{tool_call['name']}> with args: {tool_call['args']}\n")

         # No tool calling, so print AIMessage.content directly
         else:
            msg_content_list = msg.content
            for msg_content in msg_content_list:
               if 'type' in msg_content and msg_content['type'] == 'text':
                  print(f"AI: {msg_content['text']}\n")


      # If Message is instance of ToolMessage
      elif isinstance(msg, ToolMessage):
         print(f"Tool <{msg.name}> returned: {msg.content}\n")


# ┌───────────────────────────────────────────────┐
# │                  MAIN METHOD                  │
# └───────────────────────────────────────────────┘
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

   # TODO: Invoke the schema tool and hardcode the schema in the retriever agent's system prompt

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


   # ┌───────────────────────────────────────────────┐
   # │                WRAPPER NODES                  │
   # └───────────────────────────────────────────────┘
   async def orchestrator_wrapper_node(state: AgentState) -> AgentState:
      result = await orchestrator_agent.ainvoke(state)
      return result
       

   # When the graph is without Orchestrator
   async def retriever_wrapper_node(state: AgentState) -> AgentState:
      # query = state['messages'][-1].content
      # state['messages'][-1].content = f"Find data in the Neo4j Graph DB using following Natural Language Query: {query}"
      result = await retriever_agent.ainvoke(state)
      return result
   

   # async def retriever_wrapper_node(state: AgentState) -> AgentState:
   #    # Fetch the NL Query from the Orchestrator's final output
   #    nl_query = state["messages"][-1].content[0]['text'].replace("retriever:", "").strip()

   #    retriever_input = {
   #        "messages": [HumanMessage(content = f"Find restaurants in the Neo4j graph DB using following Natural Language Query: {nl_query}")]
   #    }

   #    result = await retriever_agent.ainvoke(retriever_input)
   #    return result



   # # Init State Graph
   # graph = StateGraph(AgentState)

   # # Add Nodes
   # graph.add_node("orchestrator", orchestrator_wrapper_node)
   # graph.add_node("retriever", retriever_wrapper_node)

   # # Add Edges
   # graph.add_edge(START, "orchestrator")
   # graph.add_conditional_edges(
   #    "orchestrator",
   #    conditional_edges_for_orchestrator,
   #    {
   #       "end": END,
   #       "retriever": "retriever"
   #    }
   # )
   # graph.add_edge("retriever", END)

   # # Compile the Graph
   # compiled_graph = graph.compile()



   # Init State Graph
   graph = StateGraph(AgentState)

   # Add Nodes
   graph.add_node("retriever", retriever_wrapper_node)

   # Add Edges
   graph.add_edge(START, "retriever")
   graph.add_edge("retriever", END)

   # Compile the Graph
   compiled_graph = graph.compile()


   # ┌───────────────────────────────────────────────┐
   # │                   DRIVER CODE                 │
   # └───────────────────────────────────────────────┘
   print("Agentic CLI started. Type 'exit' or 'quit' to stop.")
   messages: List[BaseMessage] = []

   while True:
      print("\n===== USER_QUERY =====\n")
      # Offload blocking stdin read to a thread
      user_input = await asyncio.to_thread(input, "Enter your question: ")
      print("\n===== USER_QUERY =====\n")

      user_input = user_input.strip()
      if user_input.lower() in ["exit", "quit"]:
         break

      # Add the user input to the messages list
      messages.append(HumanMessage(content=user_input))

      # Invoke the agentic chain here with the messages and get the results
      result = await compiled_graph.ainvoke({"messages": messages})

      print("\n===== ANSWER =====\n")
      num_new_messages = len(result["messages"]) - len(messages)
      print_new_messages(result["messages"], num_new_messages)
      print("\n===== ANSWER =====\n")

      # Continue the conversation with updated state
      messages = list(result['messages'])


# Driver Code
if __name__ == '__main__':
    asyncio.run(main())