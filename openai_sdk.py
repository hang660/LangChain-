import os
from openai import OpenAI

client = OpenAI(
    # 方案1：直接传入你的 DeepSeek API Key（适合快速测试）
    api_key="**********************************",  # 替换为你的 DeepSeek API Key
    # 方案2：从环境变量读取（更安全，推荐正式使用）
    # api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "system", "content": "你是一个有帮助的助手。"},
        {"role": "user", "content": "请介绍一下你自己？"} 
    ],
    stream=False
)

print(response.choices[0].message.content)