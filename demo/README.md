# 基于文件系统的无状态记忆系统 (STM/LTM)的测试用例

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
