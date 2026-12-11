"""DeepSeek 调用（OpenAI 兼容接口），key 从环境变量 DEEPSEEK_API_KEY 读取"""
import os

from openai import OpenAI

MODEL = "deepseek-chat"
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")


def chat(messages, tools=None, tool_choice=None, json_mode=False):
    """
    返回 (assistant 消息, token 用量)。消息是 OpenAI 格式的 dict，可直接追加到 messages 里，也直接用作 SFT 数据。
    tool_choice 用于强制调用指定工具；json_mode 让模型输出 JSON 对象。
    """
    kwargs = {}
    if tools:
        kwargs["tools"] = tools
    if tool_choice:
        kwargs["tool_choice"] = tool_choice
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0, **kwargs)
    msg = resp.choices[0].message
    out = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        out["tool_calls"] = [{"id": tc.id, "type": "function",
                              "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                             for tc in msg.tool_calls]
    usage = {"prompt": resp.usage.prompt_tokens, "completion": resp.usage.completion_tokens}
    return out, usage
