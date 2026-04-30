from .chatbot import BotConfig, ChatBot
from importlib.metadata import version

__version__ = version("chatbot-oai")
__all__ = ["BotConfig", "ChatBot", "__version__"]
