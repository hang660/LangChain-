思考：
1.模型（model）怎么知道工具tools的存在以及如何选取tools？
模型请求参数中有tools object[]参数，模型可能会调用的 tool 的列表。目前，仅支持 function 作为工具。使用此参数来提供以 JSON 作为输入参数的 function 列表。最多支持 128 个 function。
description string
function 的功能描述，供模型理解何时以及如何调用该 function。（"""Get the current weather for a given location."""）
name string
要调用的 function 名称。必须由 a-z、A-Z、0-9 字符组成，或包含下划线和连字符，最大长度为 64 个字符。
langchain在调用请求时会将用户消息与功能描述拼接作为完整信息给模型，以供模型知道工具tools的存在以及功能。

2.模型怎么调用工具的？
模型返回数据中包含"tool_calls"参数，其包含了模型需要调用的工具名称，作用，信息等；
langchain根据模型的返回描述去执行工具调用，（核心是模型决定去调用哪个工具，langchain去执行调用操作）
![alt text](IMG_20260614_192556.jpg)

3.消息
在langchain中，发送给模型的消息，模型统一返回的消息都被封装为BaseMessage，且其准备了多个BaseMessage的子类对应不同角色类型的消息
systemMesssage ----- Role: system
HumanMessage  ------Role : user
AImessage     ------Role: assistant
ToolMessage   ------ Role: tool
因此我们在使用langchain进行消息收发时，不需要再使用松散的字典消息列表格式
toolmessage主要是模型在工具调用时使用传递给模型相关调用信息的：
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