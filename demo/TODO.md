# TODO

1. 考虑添加RAG实现的记忆库（评估SQLite-vec能否支持）；
2. 添加临时存储完整代码/文档的上下文空间，可考虑直接放在temp文件中；
3. 添加messages保留功能，能够保留基于user分割的几条历史消息，确保对话连续性
4. 在chatbot-oai中，添加：工具参数校验
5. 实现skill功能，从最简单的查找skill开始，试着复现skill-finder
6. 在chatbot-oai中，提供直接操作messages的接口
