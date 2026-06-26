# LangChain 开发入门教程笔记

> 本文梳理了 LangChain 中模型工具调用（Tool Calling）的核心流程，以及消息类型体系、提示词工程、工具定义与记忆管理的基本概念，并最终实现了一个Agent实战小案例，方便入门实战与深入理解Agent相关知识以及主要开发流程。

---

## 目录

- [1. 模型如何感知工具的存在](#1-模型如何感知工具的存在)
- [2. 模型如何调用工具](#2-模型如何调用工具)
- [3. 消息类型体系](#3-消息类型体系)
- [4. 提示词](#4-提示词)
- [5. 工具（Tools）](#5-工具tools)
- [6. 记忆（Memory）](#6-记忆memory)
- [7. 实战案例演示：AI 出行推荐助手](#7-实战案例演示ai-出行推荐助手)

---

## 1. 模型如何感知工具的存在

### 1.1 `tools` 请求参数

模型请求参数中包含 `tools` 数组（`object[]`），用于声明模型**可能会调用的工具列表**。目前，仅支持 `function` 作为工具类型。使用此参数来提供以 JSON 作为输入参数的 function 列表，最多支持 **128 个 function**。

### 1.2 工具定义字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `name` | `string` | 要调用的 function 名称。必须由 a-z、A-Z、0-9 字符组成，或包含下划线和连字符，最大长度为 **64** 个字符 |
| `description` | `string` | function 的功能描述，供模型理解何时以及如何调用该 function。（例如：`"Get the current weather for a given location."`） |
| `parameters` | `object` | 函数参数定义（JSON Schema 格式），描述函数接受的输入参数及其类型 |

### 1.3 LangChain 的处理方式

LangChain 在调用请求时会将**用户消息与功能描述（description）拼接**作为完整信息提交给模型，以供模型知道工具 tools 的存在以及功能。

```
用户消息 + 工具描述列表  ──▶  模型（感知到可用工具及用途）
```

---

## 2. 模型如何调用工具

### 2.1 模型返回 `tool_calls`

模型返回数据中包含 **`tool_calls`** 参数，其包含了模型需要调用的工具名称、作用、信息等。

### 2.2 调用分工

LangChain 根据模型的返回描述去执行工具调用。**核心原则：模型决定去调用哪个工具，LangChain 去执行调用操作。**

```
模型（决策层）          LangChain（执行层）
─────────────────      ─────────────────
分析用户意图            解析 tool_calls
选择合适工具    ──▶     调用对应函数
生成调用参数            获取执行结果
                        回传结果给模型
```

![LangChain 工具调用架构](IMG_20260614_192556.jpg)

---

## 3. 消息类型体系

### 3.1 消息基类与子类

在 LangChain 中，发送给模型的消息和模型统一返回的消息都被封装为 `BaseMessage`，其提供了多个 `BaseMessage` 的子类来对应不同角色类型的消息。因此我们在使用 LangChain 进行消息收发时，**不需要再使用松散的字典消息列表格式**。

| 类名 | Role | 说明 |
|------|------|------|
| `SystemMessage` | `system` | 系统指令，设定 AI 的行为、角色和约束 |
| `HumanMessage` | `user` | 用户发送的消息/提问 |
| `AIMessage` | `assistant` | 模型生成的回复（可能包含 tool_calls） |
| `ToolMessage` | `tool` | 工具执行结果的回传消息 |

### 3.2 `ToolMessage` 的作用

`ToolMessage` 主要是模型在工具调用时使用，用于传递给模型相关调用信息。

### 3.3 多轮工具调用对话示例

以下是一次完整的天气查询对话：

```
================================ Human Message =================================

纽约的天气怎么样？
--------------------
================================== Ai Message ==================================

我来帮你查一下纽约当前的天气情况！
Tool Calls:
  getweather (call_00_tXLiqbzYvvLxv2akaOD86590)
 Call ID: call_00_tXLiqbzYvvLxv2akaOD86590
  Args:
    location: 纽约
--------------------
================================= Tool Message =================================
Name: getweather

The current weather in 纽约 is sunny with a temperature of 25°C.
--------------------
================================== Ai Message ==================================

纽约当前的天气是**晴天**，气温为 **25°C**，天气很不错呢！☀️

适合出去走走或进行户外活动～ 请问还有其他城市需要查询天气吗？
```

### 3.4 对话流程解读

| 步骤 | 消息类型 | 说明 |
|------|----------|------|
| ① | `HumanMessage` | 用户提问"纽约的天气怎么样？" |
| ② | `AIMessage`（含 tool_calls） | 模型识别需要调用天气工具，返回调用指令 |
| ③ | `ToolMessage` | LangChain 执行工具后将结果回传给模型 |
| ④ | `AIMessage`（最终回复） | 模型基于工具结果生成自然的文本回复 |

---

## 4. 提示词

### 4.1 什么是提示词

提示词就是发送给模型的消息。其中 **`SystemMessage` 就是系统提示词（System Prompt）**，可以给模型设定角色、聊天背景、任务说明。

**提示词工程**（Prompt Engineering）就是通过优化提示词使模型输出的结果更符合业务需要的过程。

### 4.2 System Prompt 的组成要素

System Prompt 通常包含以下几个部分：

| 要素 | 说明 | 示例 |
|------|------|------|
| **身份角色** | 描述 AI 的职责、沟通风格和总体目标 | "你是一个科幻作家，根据用户要求创建一个太空之都" |
| **指令说明** | 指导模型如何生成所需的响应：应该遵循哪些规则？应该做什么，以及绝对不能做什么？ | "根据用户的要求，描述太空之都的外观、功能和特点" |
| **对话示例** | 提供给定的输入示例，以及模型期望的输出（Few-shot） | 提供 user/assistant 问答对作为参考 |
| **背景信息** | 向模型提供生成响应所需要的任务额外信息 | 例如 RAG 的额外知识库数据 |

### 4.3 System Prompt 示例

以下是一个 Markdown 格式的系统提示词示例：

```markdown
# 身份
- 你是一个科幻作家，根据用户要求创建一个太空之都。

# 指令
- 根据用户的要求，描述太空之都的外观、功能和特点。
- 使用丰富的细节和生动的语言来描绘太空之都。

# 示例
user: 月球的首都是什么？
assistant: 月球的首都是"月华城"，它位于月球的正面，拥有一个巨大的透明穹顶……
user: 火星的首都是什么？
assistant: 赤晶城——深嵌于火星峡谷中的一座城市，拥有红色的建筑和闪烁的灯光……
```

### 4.4 结构化输出

对于需要**结构化输出响应**的回答，可以先定义结构化形式，再使用相关参数传入即可：

```python
from pydantic import BaseModel

class Capital(BaseModel):
    name: str
    location: str
    vibe: str
    population: int
    economy: str

agent = create_agent(
    model="deepseek-chat",
    system_prompt="你是一个科幻作家，根据用户要求创建一个太空之都。",
    response_format=Capital  # 传入结构化类型
)

response = agent.invoke({
    "messages": [HumanMessage(content="金星的首都是什么？")]
})

print(response['structured_response'])  # 结果主要存于 'structured_response' 中
```

模型会自动以该结构化形式返回结果，结果主要存于 **`structured_response`** 字段中。

---

## 5. 工具（Tools）

### 5.1 什么是工具

工具是 **Agent 的手脚**，负责执行具体任务、与外界交互。模型本身无法直接调用外部 API、操作数据库或执行计算 — 这些能力由工具提供。

### 5.2 工具调用工作流程

```
用户提问
    │
    ▼
模型分析
├── 是否需要调用工具？
├── 调用哪个工具？
└── 工具调用是否能回答用户问题？
    │
    ▼  (需要工具)
Tools 执行
├── 解析调用参数
├── 执行工具函数
└── 返回结果
    │
    ▼
模型综合结果 → 输出最终回复
```

### 5.3 自定义工具

自定义工具本质上就是一个**可调用的函数**，但这个函数不是由开发者直接调用，而是**交给模型决策调用**。因此除了定义函数本身，还需要清晰描述该工具，让模型知道如何使用，包括以下三个核心信息：

| 要素 | 说明 |
|------|------|
| **工具名** | 唯一标识，模型通过名称选择调用哪个工具 |
| **工具作用** | 功能描述，模型据此判断何时该调用此工具 |
| **工具参数** | 输入参数列表，模型生成调用时填入具体值 |

### 5.4 使用 `@tool` 装饰器定义工具

在 LangChain 中，通过 `@tool` 装饰器将普通 Python 函数转化为可供模型调用的工具。

#### 方式一：显式指定工具名和描述

```python
from langchain_core.tools import tool

@tool("square_root", description="计算一个数字的平方根")
def square_root(number: float) -> float:
    """计算一个数字的平方根"""
    if number < 0:
        raise ValueError("不能计算负数的平方根")
    return number ** 0.5
```

> 通过在 `@tool("name", description="...")` 中显式传入工具名和描述，使模型更准确地理解工具的用途。

#### 方式二：利用函数名和文档注释自动描述

```python
@tool
def add_numbers(a: float, b: float) -> float:
    """计算两个数字的和"""
    return a + b
```

> 不传入额外参数时，LangChain 会自动推断：
> - **工具名** → 函数名 `add_numbers`
> - **工具参数** → 函数参数列表 `(a, b)`
> - **工具描述** → 函数的文档注释 `"计算两个数字的和"`

#### 方式三：使用 Pydantic 模型描述复杂参数

当工具参数较多或较复杂时，可以定义 Pydantic 模型来精确描述每个参数：

```python
from pydantic import BaseModel, Field
from typing import Literal

class WeatherRequest(BaseModel):
    location: str = Field(description="要查询天气的地点")
    unit: Literal["C", "F"] = Field(default="C", description="温度单位，C表示摄氏度，F表示华氏度")
    include_forecast: bool = Field(default=False, description="是否包含未来天气预报")

@tool(args_schema=WeatherRequest, description="获取指定地点的天气信息")
def get_weather(location: str, unit: Literal["C", "F"] = "C", include_forecast: bool = False) -> str:
    """获取指定地点的天气信息"""
    forecast = "未来三天将有小雨" if include_forecast else ""
    return f"{location}的当前天气是晴朗，温度为25°C。{forecast}"
```

> 通过 `args_schema` 传入 Pydantic 模型，可以为每个参数提供详细的 `Field(description=...)` 描述，模型能够更精准地理解参数的用途和约束。

### 5.5 三种定义方式对比

| 方式 | 适用场景 | 优点 |
|------|----------|------|
| 显式指定名称 + 描述 | 简单工具，希望自定义工具名 | 直观，一行搞定 |
| 函数名 + 文档注释 | 参数少，函数名即工具名 | 简洁，利用已有文档注释 |
| Pydantic `args_schema` | 参数多、类型复杂、需要约束 | 参数描述精确，支持枚举/默认值 |

### 5.6 创建带工具的 Agent

定义好工具后，通过 `create_agent` 的 `tools` 参数将它们注册给 Agent：

```python
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage

agent = create_agent(
    model="deepseek-chat",
    tools=[square_root, add_numbers, get_weather],
    system_prompt=SystemMessage(content="你是一个智能助手，可以执行各种计算和查询天气的任务。")
)
```

### 5.7 流式调用与批量调用

**流式输出**（适合实时展示）：

```python
for token, metadata in agent.stream(
    {
        "messages": [
            HumanMessage(content="请帮我查询北京的天气，并包含未来三天的预报。")
        ]
    },
    stream_mode="messages"
):
    print(token.content, end="", flush=True)
```

**批量调用并查看完整消息**：

```python
response = agent.invoke({
    "messages": [HumanMessage(content="请帮我计算16加9的平方根是多少？")]
})

for message in response['messages']:
    message.pretty_print()
    print("-" * 20)
```

`pretty_print()` 会以格式化方式输出每一轮对话消息（包含 `HumanMessage`、`AIMessage` 的 tool_calls、`ToolMessage`），方便调试和追踪完整的工具调用链路。

### 5.8 预定义工具使用

除了自定义工具，LangChain 生态中提供了大量**已经预定义好的工具**，无需从头编写即可直接使用，涵盖联网搜索、代码执行、文件读写、API 调用等常见场景。

#### 示例：Tavily 联网搜索工具

以 `langchain_tavily` 为例，它是一个联网搜索工具，可以根据查询内容调用 API 进行搜索并返回结果。需在 `.env` 文件中配置 `TAVILY_API_KEY`：

```python
from langchain_tavily import TavilySearch

search_tool = TavilySearch(
    max_results=5,    # 最大返回结果数
    topic="general",  # 搜索主题类型
)
```

此时即通过内置函数创建了一个联网搜索工具 `search_tool`，可直接在 Agent 中使用：

```python
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

agent = create_agent(
    model="deepseek-chat",
    tools=[search_tool],
    system_prompt="你是一个智能助手，可以根据用户的要求进行联网搜索，并返回搜索结果。",
)

response = agent.invoke({
    "messages": [HumanMessage(content="蒸蚌是什么意思？")]
})

for message in response['messages']:
    message.pretty_print()
```

#### 进阶：结构化输出 + 引用溯源

有时我们希望 Agent 在回答时能**引用搜索结果**，便于用户追溯信息来源。可以结合 `response_format` 定义结构化的响应格式：

```python
from pydantic import BaseModel, Field

class Reference(BaseModel):
    title: str = Field(description="搜索结果的标题")
    url: str = Field(description="搜索结果的链接")

class AnswerInfo(BaseModel):
    answer: str = Field(description="智能体的回答")
    references: list[Reference] = Field(description="引用的搜索结果")

agent2 = create_agent(
    model="deepseek-chat",
    tools=[search_tool],
    system_prompt="你是一个智能助手，可以根据用户的要求进行联网搜索，并返回搜索结果。",
    response_format=AnswerInfo
)

response = agent2.invoke({
    "messages": [HumanMessage(content="蒸蚌是什么意思？")]
})

print(response['structured_response'])
# 输出结构包含 answer（回答）和 references（引用列表，含标题+链接）
```

> **要点**：预定义工具的使用方式与自定义工具完全一致 — 只需将其传入 `create_agent` 的 `tools` 列表即可。结合 `response_format` 可以实现带有引用溯源的结构化回答。

---

## 6. 记忆（Memory）

### 6.1 智能体记忆分类

智能体记忆分为两类：

| 类型 | 范围 | 说明 |
|------|------|------|
| **短期记忆** | 当前任务或会话的上下文 | 同一对话轮次中的历史消息，帮助模型理解当前语境 |
| **长期记忆** | 跨任务或会话的经验与知识 | 跨会话持久化的知识积累，下次打开仍可访问 |

### 6.2 LangChain 中的短期记忆机制

在 LangChain 中，短期记忆通过 **AgentState** 实现。会话历史（即消息列表）是 AgentState 的一部分。

LangChain 提供了 **Checkpoint** 对象来保存 AgentState：每一次用户与 AI 的交互都会生成一个快照，记录为一个 Checkpoint。同一会话的多个 Checkpoint 形成一个组，用**同一个 `thread_id`** 来标识和关联。

```
会话 "thread_001"
├── Checkpoint 1  (用户: "你好，我叫航航")
├── Checkpoint 2  (AI: "你好航航，很高兴认识你！")
├── Checkpoint 3  (用户: "我喜欢小猫")
├── Checkpoint 4  (AI: "小猫确实很可爱！")
└── ...
```

当使用同一个 `thread_id` 发起新请求时，Agent 会自动加载之前的对话信息（保存为 Checkpoint）拼接到上下文中，从而获得**短期记忆**能力。

### 6.3 基于内存的记忆管理（InMemorySaver）

适合测试和演示使用，数据保存在内存中，程序结束后清空：

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage

agent = create_agent(
    model="deepseek-chat",
    checkpointer=InMemorySaver(),  # 保存在内存中，适合测试和演示
    system_prompt="你是一个智能助手。"
)

# 设定 thread_id 作为会话的唯一标识符
config = {"configurable": {"thread_id": "thread_001"}}

# 第一次对话
response = agent.invoke(
    {"messages": [HumanMessage(content="你好！我叫航航，我喜欢小猫。")]},
    config
)
print(response)

# 第二次对话 — 使用同一个 thread_id
response = agent.invoke(
    {"messages": [HumanMessage(content="我是谁？我喜欢什么动物")]},
    config
)
print(response)  # Agent 能记住之前说的"航航"和"小猫"
```

> 第二次对话中，Agent 能正确回答"你叫航航，你喜欢小猫" — 因为同一个 `thread_id` 下的 Checkpoint 历史被自动加载为上下文。

### 6.4 基于数据库的记忆管理（SqliteSaver）

适合需要**持久化存储**的场景，数据保存在 SQLite 数据库文件中，程序重启后记忆仍然存在：

```python
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

# 创建 SQLite 数据库连接
conn = sqlite3.connect("memory.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)
checkpointer.setup()  # 自动建表

agent2 = create_agent(
    model="deepseek-chat",
    checkpointer=checkpointer
)

config2 = {"configurable": {"thread_id": "thread_002"}}

# 第一次对话
response = agent2.invoke(
    {"messages": [HumanMessage(content="你好！我叫小明，我喜欢小狗。")]},
    config2
)
print(response)

# 第二次对话 — 即使程序重启，记忆依然存在
response = agent2.invoke(
    {"messages": [HumanMessage(content="我是谁？我喜欢什么动物")]},
    config2
)
print(response)  # 仍能记住"小明"和"小狗"
```

### 6.5 两种记忆方案对比

| 方案 | 存储位置 | 持久性 | 适用场景 |
|------|----------|--------|----------|
| `InMemorySaver` | 内存 | ❌ 程序结束后清空 | 测试、演示、原型开发 |
| `SqliteSaver` | SQLite 数据库文件 | ✅ 持久化到磁盘 | 生产环境、需要跨会话记忆 |

### 6.6 记忆管理核心要素总结

| 概念 | 说明 |
|------|------|
| **AgentState** | Agent 的完整状态快照，包含消息历史 |
| **Checkpoint** | 每次交互自动保存的状态记录 |
| **`thread_id`** | 会话唯一标识符，同一 thread_id 下的 Checkpoint 组成同一会话 |
| **`checkpointer`** | 负责 Checkpoint 的保存与加载（内存 / 数据库） |


### 6.7 记忆管理策略

随着对话不断进行，消息历史会逐渐膨胀，导致上下文窗口被占满、token 成本上升、模型响应变慢。LangChain 提供了三种记忆管理策略来应对这一问题。

#### 策略对比

| 策略 | 做法 | 效果 | 适用场景 |
|------|------|------|----------|
| **修剪（Trim）** | 拿到消息历史后，移除前 N 条或后 N 条消息，再调用模型 | 控制上下文长度 | 早期对话价值低，仅需近期上下文 |
| **删除（Delete）** | 永久删除 AgentState 的快照 | 彻底清除指定会话的记忆 | 会话结束后的清理、隐私合规 |
| **总结摘要（Summarize）** | 先总结历史消息中的早期信息，得到消息摘要，然后用摘要 + 最近的消息形成消息列表，再调用模型 | 压缩历史但不丢失关键信息 | 长对话场景，需要保留早期重要信息 |

> **推荐**：总结摘要在三者中最为智能 — 既控制了上下文长度，又保留了早期对话的要点。

#### 使用 `SummarizationMiddleware` 实现摘要策略

LangChain 提供了 `SummarizationMiddleware` 中间件来**自动**管理对话历史。当消息数量达到设定阈值时，它会自动触发摘要，将早期对话压缩为一条摘要消息，并保留指定数量的最新消息：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import HumanMessage

checkpointer = InMemorySaver()

middleware = SummarizationMiddleware(
    model="deepseek-chat",
    trigger=("messages", 3),  # 消息数达到 3 条时触发摘要
    keep=("messages", 1)      # 摘要后保留最近的 1 条原始消息
)

agent = create_agent(
    model="deepseek-chat",
    middleware=[middleware],
    checkpointer=checkpointer
)

config: RunnableConfig = {"configurable": {"thread_id": "thread_1"}}

# 逐步构建对话历史
agent.invoke({"messages": [HumanMessage(content="你好，我是航航")]}, config)
agent.invoke({"messages": [HumanMessage(content="我最喜欢的运动是篮球")]}, config)
agent.invoke({"messages": [HumanMessage(content="我最喜欢的动物是小猫")]}, config)

# 测试：Agent 是否仍记得早期信息
final_response = agent.invoke(
    {"messages": [HumanMessage(content="你还记得我吗？")]}, config
)
print(final_response)
```

#### `trigger` 与 `keep` 参数说明

`trigger` 和 `keep` 参数均为元组，格式为 `(类型, 值)`：

| 参数 | 说明 | 可选类型 | 示例 |
|------|------|----------|------|
| `trigger` | 触发摘要的条件 | `"messages"`（消息数）、`"tokens"`（token 数）、消息占比 | `("messages", 3)` — 消息数 ≥ 3 时触发 |
| `keep` | 摘要后保留的原始记录数 | 同 trigger 类型 | `("messages", 1)` — 保留最近 1 条原始消息 |

> **工作流程**：触发条件满足 → 中间件对早期消息进行总结 → 得到一条摘要 + 保留的最近消息 → 作为上下文传入模型。这样 Agent 既能"记住"早期关键信息，又不会因上下文过长而影响性能。

---

## 7. 实战案例演示：AI 出行推荐助手

> 基于 [AI_Travel_Manage.py](AI_Travel_Manage.py) 的完整实战案例，覆盖项目结构、工具设计、工作流编排，以及开发过程中遇到的最经典痛点——**Agent 死循环（无限调用工具）**的根因分析与解决方案。

---

### 7.1 项目概览

**AI 出行推荐助手**是一个基于 LangChain + DeepSeek 的智能 Agent，核心能力是：

- 🌐 **联网搜索**：通过 Tavily 检索目的地的人文/自然风光信息
- 🌤️ **实时天气**：通过 Open-Meteo 免费 API 查询未来 7 天天气
- 🧠 **智能决策**：综合搜索结果与天气数据，生成结构化出行推荐报告

运行方式：

```bash
# 基于 LangGraph Server 启动（推荐）
uv run langgraph dev

# 或直接调用
python AI_Travel_Manage.py
```

`langgraph.json` 中已将 Agent 注册为 `travel_agent` 图节点：

```json
{
  "graphs": {
    "travel_agent": "./AI_Travel_Manage.py:agent"
  }
}
```
![Agent架构](Agent-1.png)

---

### 7.2 项目结构

```
angent_project/
├── AI_Travel_Manage.py   # 🔥 核心：出行推荐 Agent（本案例主体）
├── Tools.py              # 工具定义教学示例（三种 @tool 定义方式）
├── prompt.py             # 提示词教学示例（Markdown 格式 + 结构化输出）
├── short_memory.py       # 短期记忆教学示例（InMemorySaver）
├── memory_manage.py      # 记忆管理策略示例（SummarizationMiddleware）
├── test.py               # 天气 API 调试脚本
├── langgraph.json        # LangGraph Server 配置文件
├── pyproject.toml        # 项目依赖（uv 管理）
├── .env                  # 环境变量（API Key 等）
└── README.md             # 本教程文档
```

| 文件 | 角色 | 说明 |
|------|------|------|
| `AI_Travel_Manage.py` | **实战 Agent** | 整合搜索+天气+三阶段状态机，是本案例的核心 |
| `Tools.py` | 教学示例 | 演示 `@tool` 装饰器的三种定义方式 |
| `prompt.py` | 教学示例 | 演示 Markdown 系统提示词与 `response_format` 结构化输出 |
| `short_memory.py` | 教学示例 | 演示 `InMemorySaver` 和 `SqliteSaver` 两种记忆方案 |
| `memory_manage.py` | 教学示例 | 演示 `SummarizationMiddleware` 自动摘要策略 |
| `langgraph.json` | 部署配置 | 定义图节点入口与环境变量文件路径 |

---

### 7.3 工具设计

Agent 配备了两个工具，各司其职：

#### 工具一：Tavily 联网搜索（`web_search_tool`）

```python
from langchain_tavily import TavilySearch

web_search_tool = TavilySearch(
    max_results=4,      # 限制最大结果数，控制 Token 消耗并缩减思考范围
    topic="general",
)
```

- **用途**：检索目的地的自然风光、人文特色、景点攻略
- **设计考量**：`max_results=4` 在信息量和 Token 消耗间取得平衡

#### 工具二：天气查询（`query_weather_forecast`）

```python
@tool("query_weather_forecast",
      description="必填项：输入纯城市中文名称（如'北京'、'三亚'）。"
                  "用于查询该城市未来7天天气。严禁输入景点名。")
def query_weather_forecast(city_name: str) -> str:
    ...
```

核心设计亮点：

| 设计点 | 实现 | 目的 |
|--------|------|------|
| **内置城市坐标映射** | `_CITY_COORDS_MAP` 预置 16 个热门城市经纬度 | 减少 API 调用，加速响应 |
| **地理编码缓存** | `_GEO_CACHE` 字典缓存查询结果 | 同一城市多次出现时避免重复请求 |
| **中文兜底** | 查不到时自动追加 "中国" 重试 | 覆盖 "桂林" → "桂林 中国" 的场景 |
| **WMO 天气码转译** | `_WMO_CODE_MAP` 将数字码转为中文描述 | 模型和用户都能直观理解天气状况 |
| **并发风控** | `time.sleep(0.3)` | 防止短时间内大量请求被 API 限流 |

---

### 7.4 核心工作流：三阶段状态机

这是 Agent 的"大脑"——系统提示词采用**状态机模式**，将每次用户请求拆分为三个严格有序的阶段：

```
用户提问
    │
    ▼
🔴 阶段一：需求解析与信息检索 (Search Phase)
    │  · 分析用户诉求
    │  · 允许调用 1 次 web_search_tool
    │  · 获得结果后立刻进入下一阶段
    │
    ▼
🟡 阶段二：气象数据采集 (Weather Phase)
    │  · 景点→城市名转换（"避暑山庄"→"承德"）
    │  · 调用 query_weather_forecast
    │  · 同一城市禁止重复查询
    │
    ▼
🟢 阶段三：总结与输出 (Final Output Phase)
    │  · 停止一切数据采集工具
    │  · 综合搜索+天气数据生成推荐报告
    │  · Markdown 格式输出
    │
    ▼
最终报告（含推荐指数、入选理由、天气情报、出行贴士、最终决断）
```

**状态机的核心价值**：每一轮用户消息到来时，Agent 的状态和工具权限**自动重置**，确保每次对话独立、可预测。

#### 输出格式规范

```
🎯 需求诊断：一句话精准总结用户诉求
🏆 精选候选地（按综合推荐度降序）：
   ├── 推荐指数：⭐⭐⭐⭐
   ├── 入选理由：景色为何完美契合用户
   ├── 天气情报：出行期间天气概况，暴雨明确避雷
   └── 出行小贴士：衣物、防晒或避坑建议
💡 最终决断：综合来看最推荐去哪里
```

---

### 7.5 经典痛点：Agent 陷入"死循环"的根因分析

> 这是开发基于 LLM 工作流时最经典的痛点之一。Agent 不断调用工具或重复思考，却始终不输出最终结果。

#### 7.5.1 现象描述

在开发过程中，当尝试结合 `response_format=TravelReport`（结构化输出）时，Agent 出现如下异常行为：

```
查询天气 → 获得结果 → 再次查询天气 → 再次查询 → 再次查询 → ...
（无限循环，永远不输出最终报告）
```

或者：

```
搜索 → 思考 → "我需要更多信息" → 再次搜索 → 再次搜索 → ...
（陷入工具调用循环）
```

#### 7.5.2 根因一：提示词与框架的致命冲突 🔥

这是**最隐蔽也最关键**的原因。在 LangChain/LangGraph 中，当你传入 `response_format=TravelReport` 时，框架底层会将这个 Pydantic 模型转换成一个**隐藏工具**（例如命名为 `TravelReport` 或 `submit_final_answer`）。Agent **必须通过调用这个隐藏工具**来完成结构化输出并结束运行。

但是，系统提示词中写了这样的严厉指令：

> "必须立即停止调用任何工具，直接生成 TravelReport 结构化报告"
> "完成所有候选目的地天气采集后，立刻停止一切工具调用"

**DeepSeek 模型非常听话。** 它查完天气后，看到你严令"停止调用任何工具"，于是它**拒绝调用那个用于输出结果的隐藏工具**。它转而尝试用纯文本输出 JSON，导致：

1. LangGraph 认为任务还没完（没有调用规定的输出工具）
2. 或者解析纯文本 JSON 失败
3. 框架强行将模型拉回循环
4. 模型为了打破僵局，只能回头再调一次天气工具
5. → **死循环形成**

```
┌─────────────────────────────────────────────────┐
│  提示词："严禁调用任何工具！"                      │
│       ↓                                         │
│  模型：拒绝调用隐藏的输出工具 (TravelReport)       │
│       ↓                                         │
│  模型：尝试纯文本输出 JSON                        │
│       ↓                                         │
│  LangGraph：解析失败 / 未收到工具调用              │
│       ↓                                         │
│  框架：拉回循环，要求模型重新生成                  │
│       ↓                                         │
│  模型：不知所措，只能再调一次天气工具              │
│       ↓                                         │
│  🔄 死循环                                      │
└─────────────────────────────────────────────────┘
```

#### 7.5.3 根因二：开源模型的多任务处理能力局限

DeepSeek 等开源模型在处理"遵守复杂规则 + 调用工具 + 生成结构化输出"的多重任务时，容易出现：

- **规则优先级混乱**：无法区分"禁止数据采集工具"和"必须调用输出工具"
- **上下文遗忘**：长对话中忘记已经调用过某城市的天气，导致重复调用
- **保守策略偏好**：不确定时倾向于"再查一次"而非"就此输出"

#### 7.5.4 根因三：缺乏防循环硬件机制

提示词中的"软约束"（如"同一城市绝对禁止重复调用"）依赖于模型自身的遵守，而**模型可能在不同轮次的推理中遗忘这些约束**。框架层面没有硬性的调用次数上限或重复检测机制。

---

### 7.6 解决方案与防范建议

#### 方案一：修改提示词——解除对输出工具的"封印" ✅ 核心修复

既然框架把结构化输出当作工具，就必须在提示词里给这个工具"开绿灯"。核心思路：**明确区分"数据采集工具"和"输出工具"**。

**❌ 有问题的写法：**

```markdown
## 🟢 阶段三：总结与输出 (Final Output Phase)
1. 必须立刻停止调用任何工具，直接生成报告。
```

**✅ 修正后的写法：**

```markdown
## 🟢 阶段三：总结与输出 (Final Output Phase)
1. 数据采集已完毕。此时严禁再次调用 web_search_tool 和 query_weather_forecast。
2. 现在请调用输出工具（TravelReport / submit_final_answer）提交你的最终报告。
3. 报告中的每个字段都必须基于前面阶段采集到的真实数据填充，不得编造。
```

**关键原则：**
- 🔴 **禁止**：搜索工具、天气工具（数据采集类）
- 🟢 **允许且必须**：输出/提交工具（结果输出类）
- 永远不要说"停止调用**任何**工具"，而是**精确列出禁止调用的具体工具名**

#### 方案二：添加防循环硬守卫

在代码层面添加调用计数器和重复检测，作为提示词之外的**最后防线**：

```python
# 防循环守卫示例
_CALL_COUNTS: dict[str, int] = {}

@tool("query_weather_forecast", ...)
def query_weather_forecast(city_name: str) -> str:
    # 硬性上限：同一城市最多查询 1 次
    if _CALL_COUNTS.get(city_name, 0) >= 1:
        return f"[系统提示] 「{city_name}」天气已查询过，请直接使用已有数据，" \
               f"严禁重复调用。立即进入阶段三输出报告。"
    _CALL_COUNTS[city_name] = _CALL_COUNTS.get(city_name, 0) + 1
    # ... 正常查询逻辑
```

#### 方案三：提示词中加入 Few-Shot 防循环示例

在系统提示词中给出**正确行为**和**错误行为**的对比示例：

```markdown
### 防循环行为示例

❌ 错误行为（会导致死循环）：
  用户："下周去三亚怎么样？"
  AI：查询三亚天气 → 获得结果 → "让我再确认一下天气" → 再次查询 → 🔄

✅ 正确行为：
  用户："下周去三亚怎么样？"
  AI：查询三亚天气 → 获得结果 → 立即输出推荐报告 → ✅ 结束
```

#### 方案四：框架层面配置调用上限

部分框架支持配置最大工具调用轮次：

```python
agent = create_agent(
    model="deepseek-chat",
    tools=[web_search_tool, query_weather_forecast],
    system_prompt=system_prompt,
    # 如果框架支持，限制最大工具调用轮次
    max_iterations=6,  # 最多 6 轮工具调用后强制输出
)
```

#### 防范建议总结

| 层级 | 措施 | 效果 |
|------|------|------|
| 🥇 **提示词** | 区分"数据工具"与"输出工具"，精确禁止而非笼统禁止 | ⭐⭐⭐⭐⭐ 治本 |
| 🥈 **代码守卫** | 工具内硬性计数限制 + 重复检测 | ⭐⭐⭐⭐ 兜底 |
| 🥉 **Few-Shot** | 提示词中加入正反行为示例 | ⭐⭐⭐ 引导 |
| 🏅 **框架配置** | 设置 `max_iterations` 等硬上限 | ⭐⭐⭐ 保险 |

> **最重要的教训**：在 LLM Agent 开发中，**永远不要在提示词中说"不要调用任何工具"**。正确的做法是精确列出禁止哪些工具、允许哪些工具。因为你永远不知道框架在底层隐藏了哪些必要的"输出工具"。

---

### 7.7 本案例中的防循环实践

回头看 [AI_Travel_Manage.py](AI_Travel_Manage.py) 的最终版提示词，它采用了**不使用 `response_format`** 的策略，让模型以普通文本形式输出 Markdown 报告，从而从根本上规避了"隐藏输出工具"的冲突。同时保留了以下防循环措施：

1. **三阶段状态机**：清晰的阶段边界，每个阶段有明确的"进入条件"和"退出条件"
2. **工具调用次数限制**：搜索阶段明确"允许调用 **1 次**"
3. **重复调用禁止**：天气阶段明确"同一城市绝对禁止重复调用"
4. **地理编码缓存**：`_GEO_CACHE` 在代码层面避免重复 API 请求

这是一个务实的折中方案——牺牲了结构化输出的便利性，换来了稳定可靠的 Agent 行为。如果你的场景**必须**使用 `response_format`，请务必按照 7.6 节的方案一修正提示词。

---

## 相关资源

- [LangChain Tool Calling 指南](https://python.langchain.com/docs/how_to/tool_calling/)
- [OpenAI Function Calling 文档](https://platform.openai.com/docs/guides/function-calling)
- [DeepSeek API 文档](https://api-docs.deepseek.com/)
