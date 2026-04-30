r"""
开箱即用的，具备记忆功能的助理聊天机器人

```python
# 默认使用 OpenRouter 平台的 nemotron-3-super 模型，需要设定环境变量`DASHSCOPE_API_KEY`指定api_key
bot = ChatBot(BotConfig)
print(bot.chat("你好！简单介绍一下自己"))
```
"""
import logging

logging.basicConfig(level=logging.DEBUG)

import json
logger = logging.getLogger(__name__)
from pathlib import Path
from chatbot_oai import BotConfig, ChatBot
from openai.types.chat import (
    ChatCompletionToolUnionParam,
)

class MemBot:
    stm_file = Path("demo/memory_stm.json")
    ltm_file = Path("demo/memory_ltm.json")
    # 两个工具的 json schema 定义，用于注册工具调用
    add_mem_schema: ChatCompletionToolUnionParam = {
            "type": "function",     # 函数元素
            "function": {
                "name": "add_memory",   # 工具名称
                "description": "调用该工具，会在记忆列表中添加若干条新的记忆",  # 工具描述
                "parameters": {         # 工具参数
                    "type": "object",   # 参数的类型为JSON对象
                    "properties": {     # JSON对象的属性表
                        "mem_keys": {       # 参数对象的第一个属性：记忆键
                            "type": "array",    # 记忆键的值是数组
                            "items": {"type": "string"},    # 数组中的属性是string
                            "description": "若干条记忆描述，可以使用问句或简单陈述，不应当重复"
                        },
                        "mem_values": {     # 参数对象的第二个属性：记忆值
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "与记忆描述依次对应的记忆内容，描述的解答或详情"
                        },
                        "categories": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "与记忆描述依次对应的记忆分类",
                            "enum": ["LTM", "STM"]
                        }
                    },
                    "required": ["mem_keys", "mem_values", "categories"]
                }
            }
        }
    del_mem_schema: ChatCompletionToolUnionParam = {
            "type": "function",
            "function": {
                "name": "del_memory",
                "description": "调用该工具，会根据给定的记忆描述在记忆列表中删除若干记忆",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "del_keys": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "将要删除的若干条记忆描述，必须与已有记忆相对应"
                        },
                        "categories": {
                            "type": "array",
                            "items": {"type": "string"},
                            "enum": ["LTM", "STM"],
                            "description": "与要删除的若干条记忆描述依次对应的记忆分类"
                        }
                    },
                    "required": ["del_keys", "categories"]
                }
            }
        }

    def __init__(self, bot_config: BotConfig) -> None:
        self.bot = ChatBot(bot_config)
        self.last_word: str = ""     # 储存助手上次的对话，保证对话连贯性
        self._update_sys_prompt()
        # 注册工具函数
        self.bot.tool_register(MemBot.add_mem_schema, "add_memory", self._add_memory)
        self.bot.tool_register(MemBot.del_mem_schema, "del_memory", self._del_memory)

    def chat(self) -> None:
        """直接支持多轮对话的ChatBot"""
        print("Luna会记住关于你的一切，有什么想问的？\n\n")

        while True:
            prompt = input("(输入`q`则退出)\n...\b\b\b")
            self._update_sys_prompt()   # 更新提示词
            if prompt.strip().lower() == "q":
                break
            elif not prompt:
                print("提示词为空，请重新输入")
                continue
            else:
                result = self.bot.chat(prompt)
            self.last_word = result     # 更新last_word
            print(f"---\n\n{result}\n\n---")
            print(f"累积使用 {ChatBot.token_usage} Tokens")

            # logger.debug(self.bot.context)
            # 清除所有message，只保留`sys_prompt`
            while True:
                logger.debug(f"移除消息: {self.bot._messages.pop()['role']}")
                if self.bot._messages[-1].get("role") == "system":
                    break
        print(f"\n对话结束，共使用 {ChatBot.token_usage} Tokens")

    def _add_memory(
            self,
            mem_keys: list[str],
            mem_values: list[str],
            categories: list[str],
        ) -> str:
        """工具：增加若干记忆"""
        i = 0
        for key, value, category in zip(mem_keys, mem_values, categories):
            # 将新记忆注入
            file = MemBot.stm_file if category == "STM" else MemBot.ltm_file
            memory = self._get_memfile(file)
            memory[key] = value
            with open(file, 'w', encoding='utf-8') as f:
                json.dump(memory, f, ensure_ascii=False, indent=4)
            logger.debug(f"记忆：\"{key}\" 增加成功！")
            i += 1
        return f"add_memory 成功执行 {i} 次！"

    def _del_memory(
            self,
            del_keys: list[str],
            categories: list[str],
        ) -> str:
        """工具：删除若干记忆"""
        i = 0
        for key, category in zip(del_keys, categories):
            file = MemBot.stm_file if category == "STM" else MemBot.ltm_file
            memory = self._get_memfile(file)
            memory.pop(key)
            with open(file, 'w', encoding='utf-8') as f:
                json.dump(memory, f, ensure_ascii=False, indent=4)
            logger.debug(f"记忆：\"{key}\" 删除成功！")
            i += 1
        return f"del_memory 成功执行 {i} 次！"

    def _get_memfile(self, file: Path) -> dict:
        if not file.exists():
            logger.warning(f"记忆文件{file}不存在！")
            file.write_text("{}", encoding="utf-8")
        with file.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _update_sys_prompt(self, sys_prompt: str | None = None)->None:
        # TODO 涉及私有属性，后续再优化
        self.bot._messages[0]["content"] = sys_prompt or (  # 已经尽可能优化了token消耗
            "你是Luna，拥有动态记忆的助手，你需要严格遵守下面规则，在管理自己的记忆的同时响应用户的请求！\n"
            "<rules>\n"
            "* 即时整理：总结对话中所有信息，与现有记忆比较，调用工具删除旧记忆、添加新记忆、合并相似记忆\n"
            "* 条目规范：Key需简洁（陈述/疑问句），Value包含详情。每条记忆聚焦单一事实或对象\n"
            "* 常识内化：对话中涉及的客观事实/常识，若有助于未来对话，应总结并写入记忆\n"
            "* 静默操作：严禁在回复中强调或提示你具备的功能或正在操作的记忆。对话必须自然口语化\n"
            "* 括号内容：用户输入中的 `（...）` 代表动作/情境，你**禁止**在回复中使用括号描述动作\n"
            "* 未知处理：遇到不了解的事情大方承认或请教用户，**禁止**反问用户关于他们刚才提出的问题\n"
            f"* 连贯性：结合上次对话中你的回复继续对话，这段回复的优先级应低于现有记忆 -> {self.last_word}\n"
            "</rules>"
            "下面是你的记忆，你需要使用工具积极地不断调整它们"
            "<mamory>\n"
            "【短期记忆 (STM) - 单次对话有效】\n"
            f"<stm>{self._get_memfile(self.stm_file)}</stm>\n"
            "【长期记忆 (LTM) - 持久重要信息】\n"
            f"<ltm>{self._get_memfile(self.ltm_file)}</ltm>\n"
            "</memory>\n"
            # TODO 也许有效的更新模式是，总结信息并写入到记忆文件中，而不是判断哪些需要记忆，这样也能贴合一般的上下文拼接
        )
        logger.debug("sys_prompt 已更新")


# 测试模块
if __name__ == "__main__":

    bot_config = BotConfig(
        # 维持默认设置（通过 OpenRouter 调用模型）
        extra_body={"reasoning": {"enabled": False}},   # 适用于OpenRouter的参数，关闭思考功能
        base_url="https://openrouter.ai/api/v1",
        env_key_name="OPENROUTER_API_KEY",     # 需要手动设置环境变量
        model="tencent/hy3-preview:free"

        # 调用本地模型
        # base_url="http://localhost:9998/v1",
        # env_key_name="PRIVATE_KEY",     # 需要手动设置环境变量
        # model="Qwopus-9B-Q4_K_M.gguf"

        # 通过 Alibaba DashScope 调用模型
        # base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        # env_key_name="DASHSCOPE_API_KEY",  # 需要手动设置环境变量
        # model="qwen3.5-plus",
        # extra_body={"enable_thinking": False},  # 适用于 DashScope 平台的参数，关闭思考功能

        # 调用DeepSeek的模型
        # base_url="https://api.deepseek.com",
        # env_key_name="DEEPSEEK_API_KEY",    # 需要手动设置环境变量
        # model="deepseek-v4-flash",
        # extra_body={"thinking": {"type": "disabled"}},
    )
    bot = MemBot(bot_config)
    bot.chat()
