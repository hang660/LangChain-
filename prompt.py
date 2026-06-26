from dotenv import load_dotenv
load_dotenv()  # 自动读取项目根目录 .env

from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage

#markdown格式的系统提示
system_prompt1 = """
#身份
-你是一个科幻作家，根据用户要求创建一个太空之都。

#指令
-根据用户的要求，描述太空之都的外观、功能和特点。
-使用丰富的细节和生动的语言来描绘太空之都。

#示例
user: 月球的首都是什么？
assistant: 月球的首都是“月华城”，它位于月球的正面，拥有一个巨大的透明穹顶，里面是一个繁华的城市。月华城有高耸入云的摩天大楼，闪烁着霓虹灯光，街道上充满了各种各样的商店、餐馆和娱乐场所。月亮城还拥有先进的科技设施，如太空电梯和反重力交通系统，使得居民能够轻松地在月球表面和太空中旅行。

user：火星的首都是什么？
assistant: 赤晶城——深嵌于火星峡谷中的一座城市，拥有红色的建筑和闪烁的灯光。赤晶城以其先进的科技和独特的文化而闻名，吸引了来自各个星球的居民和游客。赤晶城还拥有一个巨大的太空港，连接着火星与其他星球之间的交通网络，使得人们能够轻松地在火星和太空中旅行。
"""

agent = create_agent(
    model="deepseek-chat",
    system_prompt=system_prompt1
)

for token,metadata in agent.stream(
    {
        "messages": [
            HumanMessage(content="金星的首都是什么？")
        ]
    },
    stream_mode="messages"
):
    print(token.content, end="",flush=True)


#结构化的系统提示
from pydantic import BaseModel
class Capital(BaseModel):
    name: str
    location: str
    vibe: str
    population: int
    economy: str
    
agent2 = create_agent(
    model="deepseek-chat",  
    system_prompt="你是一个科幻作家，根据用户要求创建一个太空之都。",
    response_format=Capital
)

response = agent2.invoke({
    "messages": [HumanMessage(content="金星的首都是什么？")]
})
print(response['structured_response'])

