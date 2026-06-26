from dotenv import load_dotenv
load_dotenv()  # 自动读取项目根目录 .env

#这里演示使用联网搜索工具tavily，它可以根据询问信息调用api进行搜索，并返回搜索结果。你可以在.env文件中配置TAVIS_API_KEY来使用该工具。
from langchain_tavily import TavilySearch
search_tool = TavilySearch(
    max_results=5,
    topic="general",
)
#此时就已经通过内置函数创建了一个联网搜索工具search_tool，你可以在agent中使用它来进行联网搜索。
#response =search_tool.invoke("蒸蚌是什么意思？")  # 这里演示了如何使用search_tool进行搜索，并返回搜索结果。
#print(response['results'])  # 打印搜索结果

#创建智能体，使用预定义工具Tavily
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
agent = create_agent(
    model="deepseek-chat",
    tools=[search_tool],
    system_prompt="你是一个智能助手，可以根据用户的要求进行联网搜索，并返回搜索结果。",
)

response = agent.invoke({
    "messages": [HumanMessage(content="蒸蚌是什么意思？")]
})

for message in response['messages']:
    message.pretty_print()  # 打印智能体的回答

#有时候我们希望智能体在回答问题时，能够引用搜索结果中的内容。为此，我们可以使用response_format来定义一个结构化的响应格式。
from pydantic import BaseModel, Field
class Reference(BaseModel):
    title: str = Field(description="搜索结果的标题")
    url: str = Field(description="搜索结果的链接")

class AnswerInfo(BaseModel):
    answer: str = Field(description="智能体的回答")
    references: list[Reference] = Field(description="引用的搜索结果")

agent2 = create_agent(
    model="deepseek-chat",
    tools=[search_tool],
    system_prompt="你是一个智能助手，可以根据用户的要求进行联网搜索，并返回搜索结果。",
    response_format=AnswerInfo 
)

response = agent2.invoke({
    "messages": [HumanMessage(content="蒸蚌是什么意思？")]
})

print(response['structured_response'])  # 打印结构化的响应，包括智能体的回答和引用的搜索结果