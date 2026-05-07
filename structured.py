from typing import List,Optional
from pydantic import BaseModel
from langchain_core.messages import BaseMessage

class Agent_response(BaseModel):
    response:str
    tool:Optional[str]="none"
    args:List[str]=[]