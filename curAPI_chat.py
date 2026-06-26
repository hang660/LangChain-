import requests

# 配置信息
API_KEY = "**********************************"  #Your DeepSeek API Key
BASE_URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-chat"  # 通用对话模型，也可使用 deepseek-coder

def deepseek_chat(prompt: str) -> str:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,# 使用 deepseek-chat 模型
        # 这里的 messages 是一个列表，可以包含多轮对话，当前示例只包含用户输入
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,  # 随机性 0~1，越高越创意
        "max_tokens": 2048
    }

    try:
        response = requests.post(BASE_URL, json=payload, headers=headers, timeout=30)# 请求超时时间设置为30秒
        res_data = response.json()# 获取返回的 JSON 数据
        
        # 解析返回内容
        if response.status_code == 200:
            return res_data["choices"][0]["message"]["content"]
        else:
            return f"请求失败：{res_data.get('error', '未知错误')}"
    except Exception as e:
        return f"网络异常：{str(e)}"

# 调用示例
if __name__ == "__main__":
    question = "请介绍一下你自己？"
    result = deepseek_chat(question)
    print("AI 回复：\n", result)