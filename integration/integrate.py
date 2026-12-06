from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
import json
from langchain_core.messages import AIMessage
from services.disease_detection.prediction import disease_Detection
from services.rag.generation import generate_answer

### State.py
class State(TypedDict):
    messages: Annotated[list, add_messages]
    image_path: str | None
    disease: str | None
    rag_context: str | None
    response: dict | None
    confidence: float | None

### Nodes.py
def router_request(state: State):

    if state.get("image_path"):
        return "diseaseDetect"

    return "ragChatbot"

def disease_Detector(state: State):
    image_path = state.get("image_path")

    if not image_path:
        return {
            "disease": None,
            "confidence": None
        }

    disease, confidence = disease_Detection(image_path)

    return{
        "disease": disease,
        "confidence": confidence
    }

def ragChatbot(state: State):

    messages = state["messages"]

    # Current user question
    user_query = messages[-1].content

    disease = state.get("disease")
    confidence = state.get("confidence")

    # ------------------------------------------------
    # Build conversation history
    # ------------------------------------------------

    history = []

    for message in messages[:-1]:

        role = "User" if message.type == "human" else "Assistant"

        history.append(
            f"{role}: {message.content}"
        )

    conversation_history = "\n".join(history)

    # ------------------------------------------------
    # Generate response
    # ------------------------------------------------

    result = generate_answer(
        question=user_query,
        disease=disease,
        confidence =confidence,
        conversation_history=conversation_history
    )

    response = result["response"]

    # ------------------------------------------------
    # Store assistant response in messages
    # ------------------------------------------------

    assistant_message = AIMessage(
        content=json.dumps(
            response,
            ensure_ascii=False
        )
    )

    return {
        "messages": [assistant_message],
        "rag_context": result["context"],
        "response": response
    }

### Graph.py
graph = StateGraph(State)

### Nodes
graph.add_node("diseaseDetect", disease_Detector)
graph.add_node("ragChatbot", ragChatbot)

### Edges

graph.add_conditional_edges(
    START,
    router_request,
    {
        "diseaseDetect": "diseaseDetect",
        "ragChatbot": "ragChatbot"
    }
)

graph.add_edge("diseaseDetect", "ragChatbot")
graph.add_edge("ragChatbot", END)

memory = MemorySaver()
app = graph.compile(
    checkpointer=memory
)