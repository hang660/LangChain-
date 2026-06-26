from dotenv import load_dotenv
load_dotenv()  # 自动读取项目根目录 .env

import time
import requests
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langchain_core.messages import HumanMessage


# 1. 工具定义

# 1.1 联网搜索工具
web_search_tool = TavilySearch(
    max_results=4, # 限制最大结果数，控制 Token 消耗并缩减大模型的思考范围
    topic="general",
)

# 1.2 Open-Meteo 天气查询工具（免费免 Key）
_CITY_COORDS_MAP = {
    "北京": (39.9042, 116.4074), "上海": (31.2304, 121.4737),
    "广州": (23.1291, 113.2644), "深圳": (22.5431, 114.0579),
    "杭州": (30.2741, 120.1551), "南京": (32.0603, 118.7969),
    "成都": (30.5728, 104.0668), "重庆": (29.4316, 106.9123),
    "三亚": (18.2528, 109.5120), "昆明": (25.0389, 102.7183),
    "丽江": (26.8721, 100.2299), "桂林": (25.2736, 110.2900),
    "哈尔滨": (45.8038, 126.5350), "厦门": (24.4798, 118.0894),
    "青岛": (36.0671, 120.3826), "西安": (34.3416, 108.9398),
}
_GEO_CACHE: dict[str, tuple[float, float] | None] = {} 

_WMO_CODE_MAP = {
    0: "晴天", 1: "大部晴朗", 2: "多云", 3: "阴天",
    45: "雾", 48: "雾凇",
    61: "小雨", 63: "中雨", 65: "大雨",
    71: "小雪", 73: "中雪", 75: "大雪",
    80: "小阵雨", 81: "阵雨", 82: "大阵雨",
    95: "雷暴", 96: "雷暴伴冰雹"
}

def _wmo_to_text(code: int) -> str:
    return _WMO_CODE_MAP.get(code, f"未知({code})")

def _geocode_city(city_name: str) -> dict | None:
    """地理编码，带缓存与中国后缀兜底"""
    cached = _GEO_CACHE.get(city_name)
    if cached is not None:
        return {"lat": cached[0], "lon": cached[1], "name": city_name}
    
    coords = _CITY_COORDS_MAP.get(city_name)
    if coords:
        _GEO_CACHE[city_name] = coords
        return {"lat": coords[0], "lon": coords[1], "name": city_name}

    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": city_name, "count": 1, "language": "zh", "format": "json"}
    try:
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code == 200:
            results = resp.json().get("results")
            if results:
                r = results[0]
                lat, lon = r["latitude"], r["longitude"]
                _GEO_CACHE[city_name] = (lat, lon)
                return {"lat": lat, "lon": lon, "name": r.get("name", city_name)}
    except Exception:
        pass

    if "中国" not in city_name:
        return _geocode_city(city_name + " 中国")

    _GEO_CACHE[city_name] = None 
    return None

@tool("query_weather_forecast", description="必填项：输入纯城市中文名称（如'北京'、'三亚'）。用于查询该城市未来7天天气。严禁输入景点名。")
def query_weather_forecast(city_name: str) -> str:
    """查询指定城市未来7天的天气预报，用于评估出游适宜度"""
    time.sleep(0.3) # 防并发风控
    geo = _geocode_city(city_name)
    if not geo:
        return f"[系统提示] 未找到「{city_name}」的坐标。请确认您输入的是纯城市名而非景点。"

    lat, lon = geo["lat"], geo["lon"]
    forecast_url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat, "longitude": lon,
        "daily": ["weathercode", "temperature_2m_max", "temperature_2m_min"],
        "timezone": "Asia/Shanghai", "forecast_days": 7,
    }
    
    try:
        resp = requests.get(forecast_url, params=params, timeout=15)
        if resp.status_code != 200:
            return "[系统提示] 天气API请求失败。"
        data = resp.json()
    except Exception:
        return "[系统提示] 网络异常，无法获取天气。"

    daily = data.get("daily", {})
    dates = daily.get("time", [])
    if not dates:
        return "暂无数据。"

    weather_codes = daily.get("weathercode", [])
    t_maxs = daily.get("temperature_2m_max", [])
    t_mins = daily.get("temperature_2m_min", [])

    lines = [f"📍{geo['name']} 未来几天天气："]
    for i in range(len(dates)):
        wcode = weather_codes[i] if i < len(weather_codes) else None
        weather_text = _wmo_to_text(wcode) if wcode is not None else "未知"
        lines.append(f"{dates[i]}：{weather_text}，{t_mins[i]}~{t_maxs[i]}℃")
    return "；".join(lines)



# 2. 系统提示词（状态机模式：解决死循环的核心）

system_prompt = """# 角色设定
你是顶级的「智能旅游规划师」，擅长结合【自然/人文风光】与【实时天气】，为用户提供精准的出行建议。

# 核心工作流（⚠️ 核心原则：以下工作流针对用户的【每一次独立提问或追问】生效。每当用户发出新消息，你的状态和工具权限自动重置回第一阶段！）

## 🔴 阶段一：需求解析与信息检索 (Search Phase)
1. 分析用户的当前诉求（不管是初次规划路线，还是针对某个具体景点的深度追问）。
2. 如果回答当前问题需要新的信息，**在当前对话轮次内，允许调用 1 次** `web_search_tool` 进行检索。
3. 【防循环红线】：在当前轮次获得搜索结果后，必须立刻进入下一阶段。绝对禁止因“结果不够完美”而在同一轮回复中反复、连续调用搜索。

## 🟡 阶段二：气象数据采集 (Weather Phase)
1. 如果当前问题涉及新的目的地，或者需要评估天气，请提取对应的**纯城市名**（转换规则："避暑山庄"->"承德"，"故宫"->"北京"）。
2. 调用 `query_weather_forecast` 获取天气。
3. 【防循环红线】：
   - 只能传入纯城市名，严禁带有景点后缀！
   - 在当前轮次的推理过程中，同一城市绝对禁止重复调用查询！

## 🟢 阶段三：总结与输出 (Final Output Phase)
1. 本轮所需的搜索和天气数据收集完毕后，**必须立刻停止调用任何工具**，直接向用户输出分析或解答。
2. 请使用清晰亲切的 Markdown 格式进行排版。
3. 如果是首次推荐，请包含推荐指数、入选理由、天气情报和出行贴士；如果是后续追问，请针对用户的问题给出详尽、深度的解答。

---
当你完成输出并回复用户后，本次工作流即告结束。当用户下一次提问时，你可以再次自由使用所有工具。

### 输出排版要求：
- 🎯 **需求诊断**：一句话精准总结用户的诉求。
- 🏆 **精选候选地**：（按综合推荐度降序排列，每个目的地需包含：）
  - **推荐指数**：如 ⭐⭐⭐⭐
  - **入选理由**：这里的景色为何完美契合用户。
  - **天气情报**：根据查询结果，概括出行这几天的天气是否适宜、气温如何。如果遇上暴雨，明确提示避雷。
  - **出行小贴士**：实用的衣物、防晒或避坑建议。
- 💡 **最终决断**：明确给出“综合来看最推荐去哪一个”的结论。
"""


# 3. 创建 Agent


agent = create_agent(
    model="deepseek-chat",
    tools=[web_search_tool, query_weather_forecast],
    system_prompt=system_prompt
)

# 使用示例 (请确保按照你的框架正确调用，如 uv run langgraph dev 等)
# inputs = {"messages": [("user", "下周想去国内看海，吃海鲜，最好能下水游玩的")]}
# result = agent.invoke(inputs)
# print(result["messages"][-1].content)

#4.运行
#set PYTHONUTF8=1
#基于langsmith的运行命令：uv run langgraph dev