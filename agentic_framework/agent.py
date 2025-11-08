from typing import TypedDict, List
from langgraph.types import Message
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# Load all env variables
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash"
)

# State Definition
class AgentState(TypedDict):
    messages: List[Message] = []
    initial_query: str
    current_query: str
    
    def add_message(self, role: str, content: str):
        self.messages.append(Message(role=role, content=content))
    
    
# Orchestrator Functions
def process_query(state: AgentState) -> AgentState:
    """
    Queries the LLM with last HumanMessages
    """
    response = llm.invoke(state["messages"][-1]) # Invoke on last message
    
    print(f"\nAI: {response.content}")
    print('=' * 50)
    
    state.add_message("Agent", response)
    return state

def make_query_decision(state: AgentState) -> AgentState:
    """
    Takes last user message and decides to update query or ask for more information
    """
    human_message = state.messages[-1] # Last message 
    
    query_prompt = f"""
    You are a Yelp review agent with information on resturants across Florida.
    You can answer general questions about resturants in this state.
    
    Given the following query, decide if you need more information (more_info), you need to access the knowledge-base (knowledge_base), or you can answer with your prior knowledege (prior_knowledege).
    
    Query: 
    {human_message}
    
    Respond with ONLY one of the following options: [more_info, knowledge_base, prior_knowledege]
    """
    
    decision = llm.invoke(query_prompt)
    
    return decision




