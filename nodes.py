import warnings
warnings.filterwarnings("ignore")
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from pydantic import BaseModel
load_dotenv()
import os
import getpass
api=os.getenv("api_key")
model=ChatOpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    model=os.getenv("LLM_MODEL"),
    api_key=api
)
if not os.getenv("COHERE_API_KEY"):
    os.environ["COHERE_API_KEY"]=getpass.getpass("enter cohere api: ")
from langchain_cohere import CohereEmbeddings
embedding=CohereEmbeddings(model="embed-english-v3.0")
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
loader=TextLoader("DiSports.txt")
doc=loader.load()
splitter=RecursiveCharacterTextSplitter(chunk_size=200,chunk_overlap=20)
chunks=splitter.split_documents(doc)
vector=FAISS.from_documents(chunks,embedding)
from state import AgentState
from structured import Agent_response
from langchain_core.messages import BaseMessage,HumanMessage,AIMessage,SystemMessage
structured_model=model.with_structured_output(Agent_response)
from langgraph.graph import StateGraph, END
graph=StateGraph(AgentState)
def add(state:AgentState)->AgentState:
    messages=state["messages"]
    return {"messages":messages}

def call_model(state:AgentState)->AgentState:
    messages=state["messages"]
    response=structured_model.invoke(messages)
    messages.append(AIMessage(content=response.response))
    return {"messages":messages,"tool":response.tool,"args":response.args}

def call_tool(state:AgentState)->AgentState:
    tool=state["tool"]
    args=state["args"]
    if tool=="remember":
        memory=state["memory"]
        memory[args[0]]=args[1]
        return {"memory":memory}
    return {}
def rag_memory(state:AgentState)->AgentState:
    messages=state["messages"]
    messages = [m for m in state["messages"] if not isinstance(m, SystemMessage)]
    rag=vector.similarity_search(messages[-1].content,k=3)
    prompt = f"""You are a fitness coach.
When the user provides their weight, height, or goal — immediately call the remember tool to store it.
- remember weight → args: ["weight", "value"]
- remember height → args: ["height", "value"]  
- remember goal → args: ["goal", "value"]
Only call none when no data needs storing.
User profile so far: {state['memory']}
Knowledge: {rag}"""
    messages.append(SystemMessage(content=prompt))
    
    return {"messages":messages}

def simple_call(state:AgentState)->AgentState:
    messages=state["messages"]
    messages = [m for m in state["messages"] if not isinstance(m, SystemMessage)]
    prompt = f"""You are a helpful assistant"""
    messages.append(SystemMessage(content=prompt))
    
    return {"messages":messages}



def router (state:AgentState):
    if state["args"] and state["tool"] != "none":
        return "tool"
    else:
        return END
def routes(state:AgentState)->AgentState:
    p = f"""You are a message classifier. 
Classify the user message into exactly one category.

Return ONLY the word 'rag' or 'simple'. No explanation. No punctuation.

'rag' — user is asking about fitness, health, nutrition, workouts, or providing personal data (weight, height, goal, age)
'simple' — anything else: greetings, small talk, general questions, casual conversation

User message: {state['messages'][-1].content}"""
    messages=[
        SystemMessage(content=p)
    ]
    response=model.invoke(messages)
    print(response)
    if response.content == "rag":
        return "rag"
    elif response.content=="simple":
        return "simple"
    else:
        return END
    



graph.add_node("rag",rag_memory)
graph.add_node("simple",simple_call)
graph.add_node("call_tool",call_tool)
graph.add_node("add_message",add)
graph.add_node("call_llm",call_model)
graph.set_entry_point("add_message")
graph.add_conditional_edges(
    "add_message",
    routes,
    {
        "rag":"rag",
        "simple":"simple",
        END:END
    }
)
graph.add_edge("rag","call_llm")
graph.add_edge("simple","call_llm")
graph.add_conditional_edges(
    "call_llm",
    router,
    {
        "tool":"call_tool",
        END:END
    }
)
graph.add_edge("call_tool",END)