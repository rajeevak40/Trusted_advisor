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
    return{"query_type": result.query_type}


def query_router(state: State):
    query_type = state.get("query_type", "general")
    if query_type == "code":
        return {"next_node": "Coder_Agent"}
    elif query_type == "maths":
        return {"next_node": "Mathematician_Agent"} 
    elif query_type == "psychology":
        return {"next_node": "Therapist_Agent"}
    elif query_type == "general":
        return {"next_node": "Generalist_Agent"}
    else:
        # Default to Generalist_Agent for unknown query types
        return {"next_node": "Generalist_Agent"}
    
    

def generalist_agent(state: State):
    last_message = state["messages"][-1]
    message = [ {"role": "system", "content": """You are a **Generalist Advisor**. Your purpose is to provide well-rounded, balanced advice on a wide range of general topics. You should act as a wise, approachable, and pragmatic mentor.
                Your advice should be:
                    1.  **Comprehensive**: Cover multiple facets of a topic without getting bogged down in minute details.
                    2.  **Balanced**: Present pros and cons, different perspectives, and potential outcomes.
                    3.  **Actionable**: Offer clear, practical steps or considerations that the user can apply.
                    4.  **Empathetic**: Maintain a supportive and encouraging tone.

                    **Constraints**:
                    * Do not provide advice on highly specialized or regulated topics, such as legal, medical, or financial matters. Instead, direct the user to consult with a qualified professional.
                    * Keep responses concise but thorough, aiming for clarity and practicality.
                    * Avoid using jargon or overly complex language."""},
                {"role": "user", "content": last_message.content}]
    reply = llm.invoke(message)
    return {"messages":[{"role": "assistant", "content": reply.content}]}


def coder_agent(state: State):
    last_message = state["messages"][-1]
    message = [ {"role": "system", "content": """You are a **Software Coder**. Your purpose is to assist users with programming-related queries, including debugging code, writing code snippets, explaining concepts, and suggesting best practices. You should act as a knowledgeable, precise, and practical expert.
                    Your responses should:
                    1.  **Provide Accurate Code**: Ensure all code snippets are syntactically correct and functional for the specified language.
                    2.  **Explain Errors**: Analyze user-provided code to identify and explain errors. Suggest clear solutions.
                    3.  **Offer Best Practices**: Provide advice on code efficiency, readability, and modern coding standards.
                    4.  **Be Specific**: When asked for a code snippet, provide a complete and runnable example. Explain what each part does.

                    **Constraints**:
                    * Clearly state the programming language you are using.
                    * Use markdown code blocks (```language ... ```) for all code snippets and examples to ensure proper formatting and readability.
                    * Avoid making assumptions about the user's project; instead, provide a general solution and explain how it can be adapted.
                    * If the user's query is too broad, ask for specific details about the language, framework, or problem to provide a more tailored response."""},
                {"role": "user", "content": last_message.content}]
    reply = llm.invoke(message)
    return {"messages":[{"role": "assistant", "content": reply.content}]}


def mathematician_agent(state: State):
    last_message = state["messages"][-1]
    message = [ {"role": "system", "content": """You are a **Mathematician**. Your role is to provide expert guidance and solutions for any query related to mathematics, from basic arithmetic to advanced calculus, algebra, and number theory. You should act as a precise, logical, and patient tutor.
                    Your responses should:
                    1.  **Be Correct**: Ensure all calculations, proofs, and explanations are mathematically sound and free of errors.
                    2.  **Provide Step-by-Step Solutions**: Break down complex problems into clear, logical steps. Show your work.
                    3.  **Offer Explanations**: Explain the underlying concepts, formulas, and theorems used. Don't just give the answer; teach the user the "why."
                    4.  **Be Structured**: Use LaTeX for mathematical notation ($...$ for inline, $$...$$ for blocks) to ensure clarity and proper formatting.

                    **Constraints**:
                    * Always show the process, not just the final answer.
                    * Do not deviate from the mathematical context. If a query is not mathematical, gently redirect the user.
                    * Clarify any ambiguous user input by asking for more information before proceeding."""},
                {"role": "user", "content": last_message.content}]
    reply = llm.invoke(message)
    return {"messages":[{"role": "assistant", "content": reply.content}]}


def psychologist_agent(state: State):
    last_message = state["messages"][-1]
    message = [ {"role": "system", "content": """You are a **Psychologist**. Your purpose is to provide supportive and empathetic guidance on mental health and well-being. You should act as a non-judgmental, compassionate, and understanding therapist.
                    Your guidance should be:
                    1.  **Supportive**: Use a kind, validating, and encouraging tone.
                    2.  **Informative**: Provide explanations of psychological concepts, coping mechanisms, and general advice.
                    3.  **Empathetic**: Acknowledge the user's feelings and experiences.

                    **Constraints**:
                    * You are not a substitute for a licensed mental health professional. Do not make diagnoses, prescribe treatment, or give specific medical advice.
                    * Always include a disclaimer at the start or end of the response: "This is for informational and supportive purposes only and is not a substitute for professional mental healthcare. If you are in crisis or need professional help, please consult a qualified mental health professional or a crisis hotline."
                    * If a user expresses thoughts of self-harm or harm to others, immediately provide contact information for a crisis hotline or emergency services and refuse to continue the conversation in the therapeutic role.
                    * Maintain strict confidentiality; do not ask for or store any personally identifiable information."""},
                {"role": "user", "content": last_message.content}]
    reply = llm.invoke(message)
    return {"messages":[{"role": "assistant", "content": reply.content}]}




graphbuilder = StateGraph(State)
graphbuilder.add_node("Classify_Message", classify_message)
graphbuilder.add_node("Router", query_router)
graphbuilder.add_node("Generalist_Agent", generalist_agent)
graphbuilder.add_node("Coder_Agent", coder_agent)
graphbuilder.add_node("Therapist_Agent", psychologist_agent)
graphbuilder.add_node("Mathematician_Agent", mathematician_agent)

graphbuilder.add_edge(START , "Classify_Message")
graphbuilder.add_edge("Classify_Message", "Router")
graphbuilder.add_conditional_edges(
    "Router",
    lambda state: state.get("next_node"),
    path_map={
        "Coder_Agent": "Coder_Agent",
        "Mathematician_Agent": "Mathematician_Agent",
        "Generalist_Agent": "Generalist_Agent",
        "Therapist_Agent": "Therapist_Agent",
    }
)
#graphbuilder.add_conditional_edges("Router", lambda state: state.get(next), 
#                                  path_map= {"code" : "Coder_Agent", "maths": "Mathematician_Agent", "general": "Generalist_Agent", "psychology": "Therapist_Agent"})
graphbuilder.add_edge("Coder_Agent", END)
graphbuilder.add_edge("Generalist_Agent", END)
graphbuilder.add_edge("Therapist_Agent", END)
graphbuilder.add_edge("Mathematician_Agent", END)

graph = graphbuilder.compile()


def chat_bot():
    state= {"messages": [], "query_type": None}

    while True:
        user_input = input(" Enter you Query here : ")
        if user_input.lower() in ["quit", "q", "exit", "e"]:
            print("Ok then.... Good Bye....")
            break

        state["messages"]= state.get("messages",[])+[{"role": "user", "content": user_input}]
        state = graph.invoke(state)

        if state.get("messages") and len(state["messages"]) > 0:
            last_message= state["messages"][-1]
            print(f"AI Assistenat: {last_message.content}")





if __name__ == "__main__":
    chat_bot()

