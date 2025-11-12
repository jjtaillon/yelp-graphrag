from typing import TypedDict, List
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# Load all env variables
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash"
)

# State Definition
class AgentState(TypedDict):
    messages: List[BaseMessage]
    current_query: str
    decision: str
    
    
# Orchestrator Functions
def process_query(state: AgentState) -> AgentState:
    """
    Queries the LLM with last HumanMessages
    """
    query = state["current_query"]
    response = llm.invoke(query)
    
    print(f"\nAI: {response.content}")
    print('=' * 50)
    
    state["messages"].append(AIMessage(content=response.content))
    return state

def make_query_decision(state: AgentState) -> AgentState:
    """
    Takes last user message and decides to update query or ask for more information
    """
    query = state["current_query"]
    
    query_prompt = f"""
    You are a Yelp review agent with information on resturants across Florida.
    You can answer general questions about resturants in this state.
    
    Given the following query, decide if you need more information (more_info), you need to access the knowledge-base (knowledge_base), you can answer with your prior knowledege (prior_knowledege), or if you can refine the user query (refine_query).
    
    Query: 
    {query}
    
    Respond with ONLY one of the following options: [more_info, knowledge_base, prior_knowledege, refine_query]
    """
    
    decision = llm.invoke(query_prompt).content.strip().lower()
    state["messages"].append(AIMessage(content=decision))
    return decision  # This tells LangGraph which node to follow next


