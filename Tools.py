from dotenv import load_dotenv
load_dotenv()  # 自动读取项目根目录 .env

from langchain_core.tools import tool

#第一种方式：使用@tool装饰器创建一个工具函数
#基于tool装饰器创建一个计算平方根的工具函数
@tool("square_root", description="计算一个数字的平方根")
def square_root(number: float) -> float:
    """计算一个数字的平方根"""
    if number < 0:
        raise ValueError("不能计算负数的平方根")
    return number ** 0.5



#第二种方式描述工具函数的参数和返回值
#函数名加文档注释描述工具
@tool
def add_numbers(a: float, b: float) -> float:
    """计算两个数字的和"""
    return a + b   



#第三种方式：使用Pydantic模型来描述工具函数的参数和返回值
#当工具参数较多较复杂时，定义Pydantic模型来描述工具的参数
from pydantic import BaseModel, Field
from typing import Literal

class WeatherRequest(BaseModel):
    location: str = Field(description="要查询天气的地点")
    unit: Literal["C", "F"] = Field(default="C", description="温度单位，C表示摄氏度，F表示华氏度")
    include_forecast: bool = Field(default=False, description="是否包含未来天气预报")

@tool(args_schema=WeatherRequest, description="获取指定地点的天气信息")
def get_weather(location: str, unit: Literal["C", "F"] = "C", include_forecast: bool = False) -> str:
    """获取指定地点的天气信息"""
    # 这里是一个占位实现，实际实现中你可能会调用天气API来获取真实的天气数据
    forecast = "未来三天将有小雨" if include_forecast else ""
    return f"{location}的当前天气是晴朗，温度为25°C。{forecast}"

from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage

agent = create_agent(
    model="deepseek-chat",
    tools=[square_root, add_numbers, get_weather],
    system_prompt=SystemMessage(content="你是一个智能助手，可以执行各种计算和查询天气的任务。")
)

for token, metadata in agent.stream(
    {
        "messages": [
            #HumanMessage(content="请帮我计算16的平方根是多少？"),
            #HumanMessage(content="请帮我计算5和7的和是多少？"),
            HumanMessage(content="请帮我查询北京的天气，并包含未来三天的预报。")
        ]
    },
    stream_mode="messages"
):
    print(token.content, end="", flush=True)    

response = agent.invoke({
    "messages": [HumanMessage(content="请帮我计算16加9的平方根是多少？")]
})  

for message in response['messages']:
    message.pretty_print()
    print("-" * 20)