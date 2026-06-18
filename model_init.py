from langchain.chat_models import init_chat_model#导入模型初始化函数ChatModel
from dotenv import load_dotenv

# 关键：先加载.env，把DEEPSEEK_API_KEY注入环境变量
load_dotenv()

#===============================模型初始化和调用示例===============================
#只需要指定模型名称，langchain会自动加载对应的模型和相关配置（url和apikey），简化了模型的使用流程
#但这种做法仅限于使用预定义的模型名称，如果需要使用自定义模型或特殊配置（langchain没有预定义的模型），需要指定模型提供者（base_url和api_key）。
model =init_chat_model(model="deepseek-chat")#初始化模型，指定使用的模型名称

#模型调用只需要使用invoke方法（阻塞式调用）stream为False，传入消息列表（messages），langchain会自动处理请求的构建和发送，并返回模型的响应结果。
response = model.invoke([
    {"role": "system", "content": "你是一个有帮助的助手。"},
    {"role": "user", "content": "请介绍一下你自己？"}
])
#print(response)
#还有简化方法，直接传入字符串，langchain会自动将其转换为消息列表（messages）格式，适合简单的单轮对话场景。
response = model.invoke("请介绍一下你自己？")#此时默认role是user，langchain会自动将字符串转换为消息列表格式

#流式调用，stream为True，模型会逐步返回生成的内容，适合需要实时显示生成结果的场景。
response = model.stream("请介绍一下你自己？")#流式调用，stream为True，模型会逐步返回生成的内容
for chunk in response:#迭代流式响应，逐步获取生成的内容
    print(chunk.content, end="")#打印每个增量内容，end=""表示不换行，连续输出生成结果


#================================智能体调用示例================================
#智能体调用示例，智能体可以集成多个工具函数，模型会根据用户输入自动选择合适的工具进行调用，适合需要多功能集成的复杂场景。
from langchain.agents import create_agent

agent = create_agent(model =model)#创建一个智能体，指定使用的模型,上面已经初始化了模型，所以这里直接传入模型对象即可
agent = create_agent(model="deep-seek-chat")#也可以直接传入模型名称，langchain会自动初始化模型并创建智能体

#调用智能体
response =agent.invoke({
    "messages": [
        {"role": "user", "content": "请介绍一下你自己？"}
    ]           
})#返回时会将回答与问题一起返回，方便后续处理和分析
#print(response)