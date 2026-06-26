from dotenv import load_dotenv
load_dotenv()  # 自动读取项目根目录 .env

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import HumanMessage
checkpointer = InMemorySaver()  # 创建内存检查点保存器

middleware = SummarizationMiddleware(
    model ="deepseek-chat",
    trigger =("messages",3),#触发器参数，达到设定值就会进行总结（参数为元组，第一位为触发器类型（Message，token，消息占比），第二位为触发器值）
    keep =("messages", 1)#保留的记录数
)  # 创建中间件实例

agent = create_agent(
    model="deepseek-chat",  
    middleware=[middleware],  # 添加中间件
    checkpointer=checkpointer  # 添加检查点保存器
)  # 创建代理实例   

config: RunnableConfig = {"configurable":{"thread_id": "thread_1"}}  # 创建可运行配置实例

#创建对话历史
agent.invoke({"messages":[HumanMessage(content="你好,我是航航")]}, config)
agent.invoke({"messages":[HumanMessage(content="我最喜欢的运动是篮球")]}, config)
agent.invoke({"messages":[HumanMessage(content="我最喜欢的动物是小猫")]}, config)

#测试效果
final_response = agent.invoke({"messages":[HumanMessage(content="你还记得我吗？")]}, config)
print(final_response)  # 输出最终响应   
#从输出可以看出，中间件在达到触发器条件后，对对话历史进行了总结，并保留了指定数量的记录（只总结为一条消息作为上下文传入），从而实现了对话历史的管理和优化。