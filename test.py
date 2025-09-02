from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph,START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from typing_extensions import TypedDict
import os
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


load_dotenv()

# Ensure the required environment variables are set
model_name = os.getenv("Model_Name")
base_url = os.getenv("BASE_URL")
api_key = os.getenv("API_KEY")

if not model_name:
    raise ValueError("Environment variable 'ModelName' is not set. Please check your .env file.")
if not base_url:
    raise ValueError("Environment variable 'BASE_URL' is not set. Please check your .env file.")

llm = ChatOpenAI(
    model=model_name,
    api_key=api_key,
    base_url=base_url
)

class message_classifier(BaseModel):
    query_type: Literal["general", "code", "maths", "psychology"] = Field (
        ..., description="classify the message based on the type of query the user had asked."
    )
    
class State(TypedDict):
    messages: Annotated[list, add_messages]
    query_type: str | None

def classify_message(state: State):
    last_message = state["messages"][-1]
    classifier_llm= llm.with_structured_output(message_classifier)
    result = classifier_llm.invoke([{"role": "system", 
                                     "content": 
                                     """Classify the user's message into one of the following categories: 
                                     - 'general' : if the query asked is general in nature and does not fall into any of the other categories
                                     - 'code' : if the query is related to any coding language, example generating a code or identifying the error
                                     - 'maths' : if the query is regarding any mathematical problems like addition, subtraction , division, square root, etc.
                                      - 'psychology': if the query is related to psychology or mental health """},
                                   {"role": "user", "content": last_message.content}])
    print(result)
    return{"query_type": result.query_type}

