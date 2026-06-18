from langchain.agents import create_agent
from langchain.tools import tool
#langchian提供了四种消息类型：SystemMessage、HumanMessage、AssistantMessage和ToolMessage，可以根据需要选择使用。
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from dotenv import load_dotenv
load_dotenv()  # 自动读取项目根目录 .env
@tool
def getweather(location: str) -> str:
    """Get the current weather for a given location."""
    # This is a mock implementation. In a real implementation, you would call a weather API.
    return f"The current weather in {location} is sunny with a temperature of 25°C."

agent =create_agent(model="deepseek-chat", tools=[getweather])

#传统传参消息
response =agent.invoke({
    "messages":[
        #{"role":"system","content":"You are a helpful assistant."},
        #{"role": "user", "content": "What is the weather like in New York?"}
        #{"role": "assistant", "content": "I can help you with that! Let me check the weather for you."}
        #{"role": "tool", "content": {"name": "getweather", "args": {"location": "New York"}}}
        SystemMessage(content="请你使用工具查询天气信息"),
        HumanMessage(content="你好我是航航"),
        AIMessage   (content="你好航航，很高兴见到你！有什么我可以帮助你的吗？"),
        HumanMessage(content="纽约的天气怎么样？"),
    ]
})
print(response)
for message in response['messages']:
    message.pretty_print()
    print("-"*20)