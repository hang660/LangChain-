from dotenv import load_dotenv
import requests
import os

# 加载环境变量
load_dotenv()
# 读取并彻底清洗密钥
key_raw = os.getenv("WEATHER_API_KEY")
if not key_raw:
    print("错误：.env 未读取到 WEATHER_API_KEY")
    exit()
key = key_raw.strip('" \t\r\n')
print(f"当前使用密钥：{key}")

# 专属项目域名
BASE_HOST = "39KVCE7TF5.re.qweatherapi.com"
geo_url = f"https://{BASE_HOST}/geo/v2/city/lookup"
print(f"请求地址：{geo_url}")

params = {
    "location": "三亚",
    "key": key
}
# 强制禁用系统/梯子代理，纯本地直连
proxies_cfg = {"http": None, "https": None}
try:
    res = requests.get(
        geo_url,
        params=params,
        proxies=proxies_cfg,
        timeout=15
    )
    print(f"HTTP状态码：{res.status_code}")
    print(f"响应头：{res.headers}")
    print(f"原始响应文本：{repr(res.text)}")
except Exception as e:
    print(f"请求异常：{str(e)}")