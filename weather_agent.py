from langchain.tools import tool
from langchain.agents import create_agent
from dotenv import load_dotenv

load_dotenv()  # 加载环境变量

#定义一个工具函数来获取天气信息
@tool
def getweather(location: str) -> str:
    """Get the current weather for a given location."""
    # This is a placeholder implementation. In a real implementation, you would
    # call a weather API to get the actual weather data.
    return f"The current weather in {location} is sunny with a temperature of 25°C."
#创建一个智能体，并将工具函数添加到智能体中
agent= create_agent(
    "deepseek-chat",
    tools=[getweather],
)
#使用智能体来获取纽约的天气信息
response = agent.invoke(
    {
        "messages": [{"role": "user", "content": "What is the weather like in New York?"}]
    }
)
#打印智能体的响应
#print(response)
for message in response['messages']:
    print(message.model_dump_json(indent=2))
    print("-"*20)