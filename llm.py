"""LLM 调用（OpenAI 兼容接口）。环境变量 LLM_PROVIDER 选择模型，默认 deepseek；key 从对应的环境变量读取"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # 读取仓库根目录 .env 中的 key（.env 在 .gitignore 里，不会提交）；已设置的环境变量优先

# 名称 -> (base_url, 模型, key 的环境变量名, 额外请求参数)
# GLM-5.3 的思考无法关闭：glm 用 reasoning_effort=low（几乎不思考，与 deepseek-chat 可比），glm-think 用默认思考
PROVIDERS = {
    "deepseek": ("https://api.deepseek.com", "deepseek-chat", "DEEPSEEK_API_KEY", {}),
    "glm": ("https://api.z.ai/api/paas/v4", "glm-5.3", "GLM_API_KEY", {"reasoning_effort": "low"}),
    "glm-think": ("https://api.z.ai/api/paas/v4", "glm-5.3", "GLM_API_KEY", {}),
}
PROVIDER = os.environ.get("LLM_PROVIDER", "deepseek")
BASE_URL, MODEL, KEY_ENV, EXTRA = PROVIDERS[PROVIDER]
client = OpenAI(api_key=os.environ[KEY_ENV], base_url=BASE_URL)


def chat(messages, tools=None, tool_choice=None, json_mode=False):
    """
    返回 (assistant 消息, token 用量)。消息是 OpenAI 格式的 dict，可直接追加到 messages 里，也直接用作 SFT 数据。
    tool_choice 用于强制调用指定工具；json_mode 让模型输出 JSON 对象。
    """
    kwargs = dict(EXTRA)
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
