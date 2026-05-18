r"""
一个开箱即用的聊天模块，支持自定义工具并调用，简单使用案例：

```python
from chatbot_oai import BotConfig, ChatBot

# 默认使用 OpenRouter 平台的 nemotron-3-super 模型，需要设定环境变量`OPENROUTER_API_KEY`指定api_key
bot = ChatBot(BotConfig())
print(bot.chat("你好！简单介绍一下自己"))
```

想要使用自己的 LLM API，请参考如下的必要修改：

```python
bot_conf = BotConfig(
    # 通过 OpenRouter 调用模型
    base_url="https://openrouter.ai/api/v1",
    env_key_name="OPENROUTER_API_KEY",  # 需要手动设置环境变量
    model="qwen3.5-flash",
    extra_body={"reasoning": {"enabled": False}},   # 适用于OpenRouter的参数，关闭思考功能
)
bot = ChatBot(bot_conf)
print(f"{'-' * 10}\n\n{bot.chat('你好！简单介绍一下自己')}\n\ntoken_usage: {ChatBot.token_usage}")
```
"""
import os
import json
import logging
from dataclasses import dataclass
from time import time
from typing import Any, Callable
from openai import OpenAI
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessageToolCall,
    ChatCompletionMessageParam,
    ChatCompletionToolUnionParam,
)
from openai.types.chat.completion_create_params import ResponseFormat

_logger = logging.getLogger(__name__)

@dataclass
class BotConfig:
    base_url: str = "https://openrouter.ai/api/v1"
    model: str = "nvidia/nemotron-3-super-120b-a12b:free"
    env_key_name: str = "OPENROUTER_API_KEY"
    api_key: str = ""

    system_prompt: str = "You are a helpful assistance"
    tools: list[ChatCompletionToolUnionParam] | None = None
    seed: int | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    response_format: ResponseFormat | None = None
    extra_body: dict[str, Any] | None = None

    max_tool_call_round: int = 10   # 最高工具调用次数

    def __post_init__(self):
        if not self.api_key:
            key = os.getenv(self.env_key_name)
            if key:
                self.api_key = key
            else:
                raise ValueError(f"Invalid API_KEY env var: {self.env_key_name} is not set")


class ChatBot:

    token_usage: int = 0    # 记录目前为止使用的token
    token_ps: float = 0     # 记录最新的平均tps

    def __init__(
            self,
            bot_config: BotConfig,
        ):
        self.bot_config = bot_config
        self._client = OpenAI(
            api_key=self.bot_config.api_key,
            base_url=self.bot_config.base_url,
        )
        self._messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": self.bot_config.system_prompt},
        ]
        self._tool_map: dict[str, Callable[..., str]] = {}
        _logger.debug("Initialization successful")

    def chat(self, user_prompt: str = "Please introduce yourself.") -> str:
        self._messages.append({"role": "user", "content": user_prompt})
        completion = self._get_responce()
        tool_call_round = 0
        while completion.choices[0].message.tool_calls:
            _logger.debug("Tool calling detected")
            tool_call_round += 1
            if tool_call_round > self.bot_config.max_tool_call_round:
                raise ValueError("Tool call rounds exceeded!")
            self._tools_handler(completion.choices[0].message.tool_calls)
            completion = self._get_responce()
        else:
            content = completion.choices[0].message.content
            if not content:
                content = ""
                raise ValueError("The content of responce is EMPTY!")
            self._messages.append({"role": "assistant", "content": content})
        return content

    def _get_responce(self) -> ChatCompletion:
        timer = time()
        _logger.debug("Request sent")
        completion = self._client.chat.completions.create(
            messages=self._messages,
            model=self.bot_config.model,
            max_tokens=self.bot_config.max_tokens,
            seed=self.bot_config.seed,
            tools=self.bot_config.tools,
            temperature=self.bot_config.temperature,
            top_p=self.bot_config.top_p,
            presence_penalty=self.bot_config.presence_penalty,
            response_format=self.bot_config.response_format,
            extra_body=self.bot_config.extra_body,
        )
        _logger.debug("Responce received")
        if completion.usage:
            tokens = completion.usage.total_tokens
            timer = time() - timer
            ChatBot.token_usage += tokens
            ChatBot.token_ps = tokens / timer
            _logger.debug(f"Average Token Throughput: {ChatBot.token_ps:.2f} tps in {timer:.2f} secs")
        else:
            _logger.warning("Token_usage not available!")
        return completion

    def tool_register(self,
        tool_schema: ChatCompletionToolUnionParam,
        function_name: str,
        function_call: Callable[..., str]
        ) -> None:
        if tool_schema.get("function", {}).get("name", "") != function_name:
            raise ValueError("Schema does not match function_name'")
        self._tool_map[function_name] = function_call
        if self.bot_config.tools is None:
            self.bot_config.tools = []
        self.bot_config.tools.append(tool_schema)
        _logger.debug("Tool registered successfully")

    def _tools_handler(self, tool_calls: list[ChatCompletionMessageToolCall]) -> None:
        self._messages.append(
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
                    } for tool_call in tool_calls
                ]
            }
        )
        for tool_call in tool_calls:
            func_name = tool_call.function.name
            func_args: dict = json.loads(tool_call.function.arguments)
            _logger.debug(f"Processing tool call: {func_name}")
            try:
                tool_result = self._tool_map[func_name](**func_args)
                _logger.debug(f"Tool call: {func_name} successful")
            except Exception as e:
                tool_result = f"ERROR: Tool call <{func_name}> with Args <{func_args}> FAILED!"
                logging.error(f"Tool call: {func_name} with Args: {func_args} FAILED!: {e}")
            self._messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result,
            })

    @property
    def context(self) -> list[ChatCompletionMessageParam]:
        return self._messages
