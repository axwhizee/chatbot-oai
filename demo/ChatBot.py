r"""
一个开箱即用的聊天模块，支持自定义工具并调用，简单使用案例：

```python
from chatbot_oai import BotConfig, ChatBot

bot = ChatBot(BotConfig())
print(bot.chat("你好！简单介绍一下自己"))
```

想要使用自己的 LLM API，请参考如下的必要修改（以 OpenRouter API 为例）：

```python
bot_conf = BotConfig(
    # 通过 OpenRouter 调用模型
    base_url="https://openrouter.ai/api/v1",
    env_key_name="OPENROUTER_API_KEY",  # 需要手动设置环境变量
    extra_body={"reasoning": {"enabled": False}},   # 适用于OpenRouter的参数，关闭思考功能
)
bot = ChatBot(bot_conf)
print(f"{'-' * 10}\n\n{bot.chat('你好！简单介绍一下自己')}\n\ntoken_usage: {ChatBot.token_usage}")
```
"""
import os
import json
import logging
from openai import OpenAI
from dataclasses import dataclass
# from collections.abc import Callable    # Python 3.9+ 的推荐写法
from typing import Any, Callable, TypedDict
# 关于 OpenAI SDK 的类型，可参考
# <https://github.com/openai/openai-python#using-types>
# <https://github.com/openai/openai-python/issues/551>
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessageToolCall,
    ChatCompletionMessageParam,
    ChatCompletionToolUnionParam,
)
from openai.types.chat.completion_create_params import ResponseFormat

logging.basicConfig(level=logging.INFO)

@dataclass
class BotConfig:
    # 默认值初始化，在类定义时（main执行前）执行
    # Base Configs
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1" # url端子
    model: str = "qwen3.5-plus"
    env_key_name: str = "DASHSCOPE_API_KEY"
    # 类定义初始化时，若环境变量未设置，给定缺省api_key值
    api_key: str = os.getenv(env_key_name) or ""

    # Model Configs
    system_prompt: str = "You are a helpful assistance"
    tools: list[ChatCompletionToolUnionParam] | None = None
    seed: int | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    # top_k: float | None = None,
    # min_p: float | None = None,
    presence_penalty: float | None = None
    # repetition_penalty: float | None = None,
    response_format: ResponseFormat | None = None
    # stream: bool | None = None
    extra_body: dict[str, Any] | None = None

    # 实用参数
    max_tool_call_round: int = 10

    # 在实例初始化时才执行
    def __post_init__(self):
        # 实例化后，再次验证api_key有效性，否则从环境变量获取
        if not self.api_key:
            key = os.getenv(self.env_key_name)
            if key:
                self.api_key = key
            else:
                raise ValueError(f"无效的API_KEY环境变量: {self.env_key_name} 未设置")

    # TODO 暂时屏蔽预设方案功能，需要优化
    # # 预设配置
    # preset: str | None = None
    # # 参数预设
    # presets: list[dict] = [
    #     {   # 文本任务 -> "text"
    #         "temperature": 1.0,
    #         "top_p": 1.00,
    #         # "top_k": 20,
    #         # "min_p": 0.0,
    #         "presence_penalty": 2.0,
    #         # "repetition_penalty": 1.0,
    #     },
    #     {   # 编码任务 -> "code"
    #         "temperature": 0.6,
    #         "top_p": 0.95,
    #         # "top_k": 20,
    #         # "min_p": 0.0,
    #         "presence_penalty": 0.0,
    #         # "repetition_penalty": 1.0,
    #     },
    #     {   # 图像/音频任务 -> "creative"
    #         "temperature": 0.7,
    #         "top_p": 0.80,
    #         # "top_k": 20,
    #         # "min_p": 0.0,
    #         "presence_penalty": 1.5,
    #         # "repetition_penalty": 1.0,
    #     },
    # ]

class ChatBot:
    """
    一个基础聊天bot类，初始化参数`BotConfig`，使用方法`chat`可以直接进行对话，调用`ChatBot.token_usage`查看token消耗情况
    若需要注册新的工具，需要调用方法`tool_register`，指明tool_schema、tool_name和工具方法的定义
    """
    token_usage: int = 0   # 统计所有bot的累计token使用量

    def __init__(
            self,
            bot_config: BotConfig,
        ):
        # 实例属性，在实例化时被创建，只属于实例，以`_`开头表示私有属性，不推荐外部直接访问
        self.bot_config = bot_config        # 关于这里，我想知道究竟怎样操作config才是规范的，需不需要`self.config`
        self._client = OpenAI(  # 实例化客户端对象
            api_key=self.bot_config.api_key,
            base_url=self.bot_config.base_url,
        )
        self._messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": self.bot_config.system_prompt},
        ]
        # 工具注册表，用于注册提供给模型的工具，采用`工具名-工具函数名`键值对
        self._tool_map: dict[str, Callable[..., str]] = {}

    def chat(self, user_prompt: str="Please introduce yourself.") -> str:
        """
        向服务器发送请求，进行单次对话，支持工具调用处理（所有工具调用视作单次对话），同时拼接messages

        仅支持区分tool_call消息与content消息的模型，若同时回复会忽视content
        """
        # messages序列应当类似于：
        # {"role": "system", "content": ...}
        # {"role": "user", "content": ...}
        # {"role": "assistant", "tool_calls": [...]}      # 发起调用
        # {"role": "tool", "tool_call_id": "...", ...}    # 调用结果，可能同时有多个调用
        # ...     # 可能的多轮工具调用
        # {"role": "assistant", "content": ...}           # 最终回复
        logging.info("请等待响应...")
        # 将用户消息拼接到message
        self._messages.append({"role": "user", "content": user_prompt})     # 考虑在`content`前加时间标签
        completion = self._get_response()
        tool_call_round = 0
        # 根据OpenAI SDK最佳实践，优先检查是否有tool_call
        while completion.choices[0].message.tool_calls:
            tool_call_round += 1
            if tool_call_round > self.bot_config.max_tool_call_round:
                raise ValueError("工具调用次数超出上限！")
            logging.info(f"检测到调用工具！正在执行第{tool_call_round}轮工具调用")
            # 在工具处理中会将assistent工具调用消息与对应tool调用结果消息拼接进messages中
            self._tools_handler(completion.choices[0].message.tool_calls)
            # 将工具调用结果返回给大模型
            completion = self._get_response()
        else:
            # 工具调用结束，检查消息回复是否有效
            content = completion.choices[0].message.content
            if content:
                logging.info("成功收到消息回复！")
            else:
                logging.warning("返回消息为空！")
                content = ""
            self._messages.append({"role": "assistant", "content": content})
        return content

    # TODO：增加多模态请求功能、流式传输功能
    def _get_response(self) -> ChatCompletion:
        """向服务器发送请求，获取结果"""
        logging.info("正在发送请求")
        logging.debug(self._messages)
        completion = self._client.chat.completions.create(    # 发送请求
            messages=self._messages,    # 可以将list类型赋给Iterable
            model=self.bot_config.model,
            max_tokens=self.bot_config.max_tokens,      # 指定最大Token限制
            seed=self.bot_config.seed,                  # 指定种子
            tools=self.bot_config.tools,                # 指定调用的工具
            # tools=self.config.tools or [],            # 指定调用的工具
            temperature=self.bot_config.temperature,    # 较低温度可以保证输出稳定性和事实性
            top_p=self.bot_config.top_p,
            # top_k=self.config._top_k,
            # min_p=self.config._min_p,
            presence_penalty=self.bot_config.presence_penalty,
            # repetition_penalty=self.config._repetition_penalty,
            response_format=self.bot_config.response_format,
            # stream=self.bot_config.stream,  # 若该参数因为Pylance报错无法使用，可采用下面的写法
            extra_body=self.bot_config.extra_body,
        )
        # # OpenAI SDK推荐的解决Pylance报错的写法
        # kwargs = {  # 必须的参数
        #     "messages": self._messages,
        #     "model": self.bot_config.model,
        # }
        # if self.bot_config.max_tokens is not None:
        #     kwargs["max_tokens"] = int(self.bot_config.max_tokens)
        # if self.bot_config.seed is not None:
        #     kwargs["seed"] = int(self.bot_config.seed)
        # if self.bot_config.tools is not None:
        #     kwargs["tools"] = self.bot_config.tools
        # if self.bot_config.temperature is not None:
        #     kwargs["temperature"] = float(self.bot_config.temperature)
        # if self.bot_config.top_p is not None:
        #     kwargs["top_p"] = float(self.bot_config.top_p)
        # if self.bot_config.presence_penalty is not None:
        #     kwargs["presence_penalty"] = float(self.bot_config.presence_penalty)
        # if self.bot_config.response_format is not None:
        #     kwargs["response_format"] = self.bot_config.response_format
        # # if self.bot_config.stream is not None:
        # #     kwargs["stream"] = bool(self.bot_config.stream)
        # if self.bot_config.extra_body is not None:
        #     kwargs["extra_body"] = self.bot_config.extra_body
        # completion = self._client.chat.completions.create(**kwargs)
        logging.debug(completion.choices[0].message.model_dump_json())     # 展示返回响应
        # logging.debug(completion.to_dict)   # 使用OpenAI提供的 to_dict 将响应转化为普通Python字典
        logging.info("请求成功！")
        if completion.usage:
            ChatBot.token_usage += completion.usage.total_tokens    # 累计token使用情况
            logging.info(f"累计使用 {ChatBot.token_usage} Tokens")
        else:
            logging.warning("本次请求无法解析token使用量！")
        return completion

    def tool_register(self,
        tool_schema: ChatCompletionToolUnionParam,
        function_name: str,
        function_call: Callable[..., str]
        ) -> None:
        """"用于注册工具，工具函数的返回值是`str`类型的告知LLM的处理结果"""
        # 注册函数名与函数实现
        self._tool_map[function_name] = function_call
        
        # 注册 Schema 以便LLM识别
        if self.bot_config.tools is None:
            self.bot_config.tools = []
        self.bot_config.tools.append(tool_schema)
        logging.info(f"工具 '{function_name}' 已注册")

    def _tools_handler(self, tool_calls: list[ChatCompletionMessageToolCall]) -> None:
        """处理工具调用，并在messages中添加"assistance"和"tool"的信息"""
        self._messages.append(  # 记录助手的工具调用记录，为了避免Pylance报错，未直接使用模型的调用请求
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        }
                    } for tool_call in tool_calls   # 列表推导式写法，结构：`{ "key": [ ... for ... ] }`
                ]
            }
        )
        # 从工具调用中逐个检查是否调用
        for tool_call in tool_calls:
            func_name = tool_call.function.name
            # 以JSON格式解析传入工具的参数，结果为Python字典
            func_args: dict = json.loads(tool_call.function.arguments)
            logging.info(f"调用工具：{func_name}, 参数表：{func_args}")
            # 调用注册的函数，使用`func_name`索引，参数采用`**kwargs`解析
            try:
                tool_result = self._tool_map[func_name](**func_args)
            except Exception as e:
                tool_result = f"工具 {func_name} 调用失败！参数表：{func_args}"
                print(f"警告！工具 {func_name} 调用失败！")
                logging.error(f"工具 {func_name} 调用失败：{e}")
            self._messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result,
            })

    # TODO：对外提供上下文接口
    def show_context(self):
        print(self._messages)


if __name__ == "__main__":

    bot_conf = BotConfig(
        # 维持默认设置（Alibaba DashScope平台）
        # model="deepseek-v4-flash",
        temperature=1.0,    # TODO：现在dashscope要求temperature必须为float而不能是None了？？
        extra_body={"enable_thinking": False},

        # 调用本地模型
        # base_url="http://localhost:9998/v1",
        # env_key_name="PRIVATE_KEY",     # 需要手动设置环境变量
        
        # 通过OpenRouter调用模型
        # base_url="https://openrouter.ai/api/v1",
        # env_key_name="OPENROUTER_API_KEY",  # 需要手动设置环境变量
        # extra_body={"reasoning": {"enabled": False}},   # 适用于OpenRouter的参数，关闭思考功能

        # 调用通过阿里FunctionAI部署的模型
        # base_url="https://qwen-b-a-gcmzol-idritxyuxj.cn-hangzhou.fcapp.run/v1",
        # env_key_name="ALI_FC_KEY",  # 需要手动设置环境变量
        # model="tclf90/Qwen3.6-27B-AWQ",
        # extra_body={"enable_thinking": False}

        # 调用DeepSeek的模型
        # base_url="https://api.deepseek.com",
        # env_key_name="DEEPSEEK_API_KEY",    # 需要手动设置环境变量
        # model="deepseek-v4-flash",
        # extra_body={"thinking": {"type": "disabled"}},

        # 其他设置
        # response_format={"type": "json_object"},    # 以JSON对象格式返回响应，方便解析
    )
    bot = ChatBot(bot_conf)
    print(f"{'-' * 10}\n\n{bot.chat('你好！简单介绍一下自己')}\n\ntoken_usage: {ChatBot.token_usage}")
