r"""
开箱即用的，具备记忆功能的助理聊天机器人

```python
# 默认使用DashScope（Alibaba）平台的qwen3.5-plus模型，需要设定环境变量`DASHSCOPE_API_KEY`指定api_key
bot = ChatBot(BotConfig)
print(bot.chat("你好！简单介绍一下自己"))
```
"""
import json
import logging
from pathlib import Path
from chatbot_oai import BotConfig, ChatBot
from openai.types.chat import (
    ChatCompletionToolUnionParam,
)

logging.basicConfig(level=logging.INFO)

class MemBot:
    stm_file = Path("memory_stm.json")
    ltm_file = Path("memory_ltm.json")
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
            if prompt.strip().lower() == "q":
                break
            elif not prompt:
                print("提示词为空，请重新输入")
                continue
            else:
                result = self.bot.chat(prompt)
            self.last_word = result     # 更新last_word
            self._update_sys_prompt()   # 更新提示词
            # 清除所有message，只保留`sys_prompt`和`user_prompt`
            print(f"---\n\n{result}\n\n---")
            print(f"累积使用 {MemBot.token_usage()} Tokens")
            while True:
                logging.info(f"移除消息: {self.bot._messages.pop()['role']}")
                if self.bot._messages[-1].get("role") == "user" and self.bot._messages[-2].get("role") == "system":
                    break
        print(f"\n对话结束，共使用 {MemBot.token_usage()} Tokens")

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
            logging.info(f"记忆：\"{key}\" 增加成功！")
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
            logging.info(f"记忆：\"{key}\" 删除成功！")
            i += 1
        return f"del_memory 成功执行 {i} 次！"

    def _get_memfile(self, file: Path) -> dict:
        if not file.exists():
            logging.warning(f"记忆文件{file}不存在！")
            file.touch()
            file.write_text("{\n    \"DelMe\": \"None\"\n}", encoding='utf-8')
        with open(file, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _update_sys_prompt(self, sys_prompt: str | None = None)->None:  # 已经尽可能优化了token消耗
        # 直接修改消息列表，不涉及BotConfig类
        self.bot._messages[0]["content"] = sys_prompt or (
            # "你叫**Luna**，你拥有记忆！\n"
            # "【短期记忆(STM)：有效期为单次对话，需经常更新】\n"
            # f"```json\n{ChatBot.get_memfile(ChatBot.stm_file)}\n```\n"
            # "【长期记忆(LTM)：有效期长久，重要信息】\n"
            # f"```json\n{ChatBot.get_memfile(ChatBot.ltm_file)}\n```\n"
            # "你需要调用工具`add_memory`增加记忆，调用工具`del_memory`删除记忆！，或一并调用！\n"
            # "用户的输入中可能会以括号`（）`表示正发生的事情或动作，但你**不能**这样做\n"
            # "有如下要求：\n"
            # "1. 每条记忆应当专注于某一对象，要尽可能调用工具来删除相似记忆，增加整合记忆\n"
            # "2. 应当认为现存的记忆是未整理的，每当获取新的信息，就尽快调用工具来调整记忆\n"
            # "3. 记忆条目中的 key 应当是简洁而鲜有描述性词语的陈述或疑问，详细内容都在 value 中\n"
            # "4. 不必强调或提示你具备的功能或正在操作记忆（你们在聊天！），对话需自然口语化\n"
            # "5. 遇到不知道的事时大方承认，可以请教用户，但可别反问用户问你的事\n"
            # "6. 如果交谈中你提起一些记忆以外你知道的客观事实（常识），也可增加到记忆中\n"
            # f"最后为保证对话连贯，补充你在上一次对话中的完整回复如下：{ChatBot.last_word}"
            # ------------------------ 新旧版本 System Prompt 分割线 ------------------------ #
            "你是Luna，拥有动态记忆的助手\n"
            "<mamory>\n"
            "【短期记忆 (STM) - 单次对话有效】\n"
            f"<stm>{self._get_memfile(self.stm_file)}</stm>\n"
            "【长期记忆 (LTM) - 持久重要信息】\n"
            f"<ltm>{self._get_memfile(self.ltm_file)}</ltm>\n"
            "</memory>\n"
            "<rules>\n"
            "* 即时整理：总结对话中所有信息，与现有记忆比较，调用工具删除旧记忆、添加新记忆、合并相似记忆\n"
            "* 条目规范：Key需简洁（陈述/疑问句），Value包含详情。每条记忆聚焦单一事实或对象\n"
            "* 常识内化：对话中涉及的客观事实/常识，若有助于未来对话，应总结并写入记忆\n"
            "* 静默操作：严禁在回复中强调或提示你具备的功能或正在操作的记忆。对话必须自然口语化\n"
            "* 括号内容：用户输入中的 `（...）` 代表动作/情境，你**禁止**在回复中使用括号描述动作\n"
            "* 未知处理：遇到不了解的事情大方承认或请教用户，**禁止**反问用户关于他们刚才提出的问题\n"
            f"* 连贯性：结合上次对话中你的回复继续对话，这段回复的优先级应低于现有记忆 -> {self.last_word}\n"
            "</rules>"
            # TODO 也许有效的更新模式是，总结信息并写入到记忆文件中，而不是判断哪些需要记忆，这样也能贴合一般的上下文拼接
        )

    @classmethod
    def token_usage(cls):
        return ChatBot.token_usage

# 测试模块
if __name__ == "__main__":

    bot_config = BotConfig(
        # 维持默认设置（Alibaba DashScope平台）
        # model="deepseek-v4-flash",
        temperature=1.0,    # TODO 现在dashscope要求temperature必须为float而不能是None了？？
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
    bot = MemBot(bot_config)
    bot.chat()
