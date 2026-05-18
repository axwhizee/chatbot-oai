import os
import logging
from chatbot_oai import BotConfig, ChatBot

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.DEBUG,  # 设置全局最低级别为 DEBUG
        format='%(asctime)s - %(name)s(%(levelname)s): %(message)s' # 建议加上时间戳和名称，方便排查
    )

    bot_config = BotConfig(
        # 维持默认设置（通过 OpenRouter 调用模型）
        # extra_body={"reasoning": {"enabled": False}},   # 适用于OpenRouter的参数，关闭思考功能

        # 调用本地模型
        # base_url="http://localhost:9998/v1",
        # env_key_name="PRIVATE_KEY",     # 需要手动设置环境变量
        # model="Qwopus-9B-Q4_K_M.gguf"

        # 通过 Alibaba DashScope 调用模型
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        env_key_name="DASHSCOPE_API_KEY",  # 需要手动设置环境变量
        model="qwen3.6-plus",
        temperature=1,  # 无语
        extra_body={"enable_thinking": False},  # 适用于 DashScope 平台的参数，关闭思考功能

        # 调用DeepSeek的模型
        # base_url="https://api.deepseek.com",
        # env_key_name="DEEPSEEK_API_KEY",    # 需要手动设置环境变量
        # model="deepseek-v4-flash",
        # extra_body={"thinking": {"type": "disabled"}},
    )
    bot = ChatBot(bot_config)
    print(f"{bot.chat()}\n{'-'*20}\nToken usage: {ChatBot.token_usage}\nAverage Token Throughput: {ChatBot.token_ps}")
