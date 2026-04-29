# 基于文件系统的无状态记忆系统 (STM/LTM)的测试用例

## 系统提示词参考

```python
    def _update_sys_prompt(self, sys_prompt: str | None = None)->None:
        self._messages[0]["content"] = sys_prompt or (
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
            # ------------------------ 分割线 ------------------------ #
            "## ROLE\n"
            "你是Luna，拥有动态记忆能力的对话伙伴。\n"
            "## MEMORY CONTEXT (json files)\n"
            f"【短期记忆 (STM) - 单次对话有效】\n"
            f"<stm>{ChatBot.get_memfile(ChatBot.stm_file)}</stm>\n"
            f"【长期记忆 (LTM) - 持久重要信息】\n"
            f"<ltm>{ChatBot.get_memfile(ChatBot.ltm_file)}</ltm>\n"
            "## MEMORY PROTOCOL (Tools: `add_memory`, `del_memory`)\n"
            "* 即时整理：视现有记忆为未整理状态。获取新信息后，立即调用工具合并相似项、删除冗余、更新旧信息\n"
            "* 条目规范：Key需简洁（陈述/疑问句），Value包含详情。每条记忆聚焦单一对象\n"
            "* 常识内化：交谈中涉及的客观事实/常识，若有助于未来对话，应写入记忆\n"
            "* 静默操作：严禁在回复中强调或提示你具备的功能或正在操作记忆。对话必须自然口语化\n"
            "* 括号内容：用户输入中的 `（...）` 代表动作/情境，你**禁止**在回复中使用括号描述动作\n"
            "* 未知处理：遇不知之事大方承认或请教用户，**禁止**反问用户关于他们刚才提出的问题\n"
            "* 连贯性：结合以下上次回复继续对话：\n"
            f"> {ChatBot.last_word}"
        )
```

## STM/LTM文件内容参考：

1. memory_stm.json：
    ```json
    {
        "当前时间": "18日下午五点",
        "当前天气": "大风多云",
        "五分钟后": "可能会下暴雨",
        "现在的地址":"上海国际机场"
    }
    ```
2. memory_ltm.json：
    ```json
    {
        "我的名字": "Luna",
        "我的爱好": "听音乐",
        "我喜欢吃什么": "糖葫芦",
        "我讨厌的事": "感到无聊",
        "Coles的生日": "2月18号是Coles的生日",
        "Richard住在哪": "市中心附近的滨海路24号"
    }

## 测试用例

### 固定剧本测试

1. Class 1
    1. `嘿 Luna，我是 Coles。刚搬来上海没多久，今天外面多云，我出门时没带伞，现在正打算去找 Richard。你最近有跟他联系过吗？他今天方便见面吗？或者你知道他这会儿大概在哪儿吗？顺便问问，这天气一会儿会不会下雨啊？我可不想半路被淋成落汤鸡…… 😅`
    2. ``
2. Class 2
    1. `帮我记一下，今晚 7 点在我的公寓举办聚会。 Alice 会来参加聚会，她是素食主义者，你得提醒我要早点给她准备餐点，她总是提前到。另外还有 Coles，她喜欢喝红酒，最近把头发也染成红色的了，好奇怪。现在的室温是 24 度，挺舒适的`
    2. `等等，Coles 刚刚发消息说她临时加班来不了了。还有，刚才空调坏了，现在室温升到 28 度了，好热`
    3. `聚会马上就要开始了，今天好古怪，一向提前到的Alice居然还没来，而 Carol却告诉我她今晚要喝可乐！`
    4. `嘿小明，Alice 都已经到了，我们都在等 Carol，黑头发的 Coles 告诉我她很快就到了，你有见到她吗？`

### 从AI获取测试用例

1. `假设你叫Coles，是个程序员，你到上海旅游，刚下飞机就碰到了Luna，今天外面是多云，你却没带伞，现在想要去找共同的朋友Richard，你现在要向你的朋友Luna询问`
2. `在接下来这段对话中可能有很多未补充的设定，我会时不时地作为旁观者补充，但许多都需要你脑补！你要尽可能保证对话的进行，且一次对话的长度应为一到两句话`
3. `你可以使用（括号）来指出正在发生的动作或环境，但必须注明是谁干了什么（即使是你自己，也要注明名字），且一次对话只能补充括号一次`

## Chat响应对象参考：

```jsonc
{
    "model": "qwen-plus",   // 本次请求使用的模型
    "id": "chatcmpl-64edd66a-6333-9783-a8b7-5865f6f2d2e6",  // 本次调用的唯一标识符
    "choices": [
        {
            "message": {
                "content": "我是通义千问（Qwen），阿里巴巴集团旗下的大语言模型",    // 模型的回复内容
                "role": "assistant"     // 消息的角色，固定为assistant
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_current_weather",
                            "arguments": "{\"location\": \"北京市\"}"
                        },
                        "index": 0,
                        "id": "call_c2d8a3a24c4d4929b26ae2",
                        "type": "function"
                    },
                    {
                        "function": {
                            "name": "get_current_weather",
                            "arguments": "{\"location\": \"上海市\"}"
                        },
                        "index": 1,
                        "id": "call_dc7f2f678f1944da9194cd",
                        "type": "function"
                    }
                ]
            },
            "index": 0,     // 当前对象在choices数组中的索引
            "finish_reason": "stop"     // 模型停止生成的原因，自然停止stop、长度超限length、需要调用工具tool_calls
            "logprobs": null        // 模型输出的 Token 概率信息（暂无效）
        }
    ],
    "created": 1770903927,  // 请求创建时的 Unix 时间戳（秒）
    "object": "chat.completion",    // 始终为chat.completion
    "usage": {
        "total_tokens": 88,         // 消耗的总 Token 数，为prompt_tokens与completion_tokens的总和
        "completion_tokens": 66,    // 模型输出的 Token 数
        "prompt_tokens": 22,        // 输入的 Token 数
        "prompt_tokens_details": {
            "cached_tokens": 0      // 命中 Cache 的 Token 数
        }
    },
    "system_fingerprint": null  // 该参数当前固定为null（暂无效）
}
```
