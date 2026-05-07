from typing import TypedDict,List,Optional
from langchain_core.messages import BaseMessage,HumanMessage,AIMessage,SystemMessage
class AgentState(TypedDict):
    messages:list[BaseMessage]
    memory:dict
    tool:str
    args:List[str]