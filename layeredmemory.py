from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv()
llm = ChatOpenAI(model="gpt-4", temperature=0, openai_api_key=os.getenv("OPENAI_API_KEY"))
from langchain.tools import tool

@tool("add", description="Add two integers and return the sum.")
def add(a: int, b: int) -> int:
    return a + b

@tool("multiply", description="Multiply two integers and return the product.")
def multiply(a: int, b: int) -> int:
    return a * b
tools = [multiply, add]
tool_by_name = {tool.name: tool for tool in tools}
model_with_tools = llm.bind_tools(tools)

from langchain.messages import AnyMessage
from typing_extensions import TypedDict, Annotated
from typing import List
import operator

class MessageState(TypedDict):
    messages: Annotated[List[AnyMessage], operator.add]
    llm_calls: int

from langchain.messages import SystemMessage, HumanMessage
def llm_call(state: dict):
    """LLM decides whether to call a tool or not"""

    return {
        "messages": [
            model_with_tools.invoke(
                [
                    SystemMessage(
                        content="You are a helpful assistant tasked with performing arithmetic on a set of inputs."
                    )
                ]
                + state["messages"]
            )
        ],
        "llm_calls": state.get('llm_calls', 0) + 1
    }

from langchain.messages import ToolMessage
from typing import Literal
from langgraph.graph import StateGraph, START, END

def should_continue(state: dict) -> Literal["tool_node", END]:
    """decides to continue to loop or stop based on whether LLM made a tool call"""
    messages = state['messages']
    last_message = messages[-1]

    if last_message.tool_calls:
        return "tool_node"
    else:
        return END
    
#build work flow
agent_builder = StateGraph(MessageState)

# Add nodes
agent_builder.add_node('llm_call', llm_call)
agent_builder.add_node('tool_node', tool_node)
# Add edges to connect nodes
agent_builder.add_edge(START, 'llm_call')
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    ['tool_node', END]
)
agent_builder.add_edge('tool_node', 'llm_call')
# compile the agent
agent =agent_builder.compile()

#show the agent
from IPython.display import display, Image
display(Image(agent.get_graph(xray=True).draw_mermaid_png()))

#invoke
from langchain.messages import SystemMessage
messages = [HumanMessage(content= "What is the sum of 4 and 3?")]
messages = agent.invoke({"message": messages})
for m in messages['messages']:
    m.pretty_print()

