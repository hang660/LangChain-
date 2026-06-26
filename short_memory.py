from dotenv import load_dotenv
load_dotenv()  # 自动读取项目根目录 .env

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import SystemMessage, HumanMessage

#基于内存的记忆保存管理
agent = create_agent(
    model="deepseek-chat",
    checkpointer=InMemorySaver(),#保存在内存中，适合测试和演示使用
    system_prompt="你是一个智能助手。"
)

#设定thread_id，作为会话的唯一标识符，便于在后续的请求中继续使用同一个会话
config = {"configurable": {"thread_id": "thread_001"}}
#第一次对话
response = agent.invoke(
    {"messages": [HumanMessage(content="你好！我叫航航，我喜欢小猫。")]},
    config
)
print("===========================================================================")

print(response)
#第二次对话
response = agent.invoke(
    {"messages": [HumanMessage(content="我是谁？我喜欢什么动物")]},
    config
)
print(response)
print("===========================================================================")

#基于数据库的记忆保存管理
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

#创建一个SQLite数据库连接
conn = sqlite3.connect("memory.db", check_same_thread=False)
#初始化Checkpoint
checkpointer = SqliteSaver(conn)
#自动建表
checkpointer.setup()

#创建智能体，使用SQLite保存记忆
agent2 = create_agent(
    model="deepseek-chat",
    checkpointer=checkpointer
)   

config2 = {"configurable": {"thread_id": "thread_002"}}
#第一次对话
response = agent2.invoke(
    {"messages": [HumanMessage(content="你好！我叫小明，我喜欢小狗。")]},
    config2
)
print(response) 
print("===========================================================================")
#第二次对话
response = agent2.invoke(
    {"messages": [HumanMessage(content="我是谁？我喜欢什么动物")]},
    config2
)
print(response)
print("===========================================================================")