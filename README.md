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