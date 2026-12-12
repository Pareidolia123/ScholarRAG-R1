"""LLM 调用（OpenAI 兼容接口）。环境变量 LLM_PROVIDER 选择模型，默认 deepseek；key 从对应的环境变量读取"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # 读取仓库根目录 .env 中的 key（.env 在 .gitignore 里，不会提交）；已设置的环境变量优先

# 名称 -> (base_url, 模型, key 的环境变量名, 额外请求参数)
# GLM-5.3 的思考无法关闭：glm 用 reasoning_effort=low（几乎不思考，与 deepseek-chat 可比），glm-think 用默认思考
# deepseek-think（deepseek-reasoner）会返回思考过程，网页演示用来展示
# deepseek-sample 用 temperature=0.7 给训练题多次采样轨迹（其余默认 temperature=0）
# qwen 是本地 vLLM 服务（阶段 4），服务端和客户端用同一个环境变量 VLLM_API_KEY 作口令；每轮最多生成 2048 token；
# qwen-lora 是同一服务里以 --lora-modules qwen-lora=<检查点> 挂载的 LoRA（SFT / GRPO 的结果）
PROVIDERS = {
    "deepseek": ("https://api.deepseek.com", "deepseek-chat", "DEEPSEEK_API_KEY", {}),
    "deepseek-sample": ("https://api.deepseek.com", "deepseek-chat", "DEEPSEEK_API_KEY", {"temperature": 0.7}),
    "deepseek-think": ("https://api.deepseek.com", "deepseek-reasoner", "DEEPSEEK_API_KEY", {}),
    "glm": ("https://api.z.ai/api/paas/v4", "glm-5.3", "GLM_API_KEY", {"reasoning_effort": "low"}),
    "glm-think": ("https://api.z.ai/api/paas/v4", "glm-5.3", "GLM_API_KEY", {}),
    "qwen": ("http://localhost:8000/v1", "Qwen2.5-7B-Instruct", "VLLM_API_KEY", {"max_tokens": 2048}),
    "qwen-lora": ("http://localhost:8000/v1", "qwen-lora", "VLLM_API_KEY", {"max_tokens": 2048}),
}


class LLM:
    """一个 OpenAI 兼容接口的模型。批量实验用环境变量里的默认模型；网页演示按用户填写的接口地址、模型和 key 各建一个"""

    def __init__(self, base_url, model, api_key, extra):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model, self.extra = model, extra

    def chat(self, messages, tools=None, tool_choice=None, json_mode=False):
        """
        返回 (assistant 消息, token 用量)。消息是 OpenAI 格式的 dict，可直接追加到 messages 里，也直接用作 SFT 数据。
        tool_choice 用于强制调用指定工具；json_mode 让模型输出 JSON 对象。
        思考模型（如 GLM-5.3）的思考过程放在消息的 reasoning 字段，追加到 messages 之前要取走。
        """
        kwargs = {"temperature": 0, **self.extra}
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(model=self.model, messages=messages, **kwargs)
        msg = resp.choices[0].message
        out = {"role": "assistant", "content": msg.content or ""}
        if getattr(msg, "reasoning_content", None):
            out["reasoning"] = msg.reasoning_content
        if msg.tool_calls:
            out["tool_calls"] = [{"id": tc.id, "type": "function",
                                  "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                 for tc in msg.tool_calls]
        usage = {"prompt": resp.usage.prompt_tokens, "completion": resp.usage.completion_tokens}
        return out, usage


def from_provider(name, api_key=None):
    """按 PROVIDERS 里的名称建模型；不给 api_key 时读对应的环境变量"""
    base_url, model, key_env, extra = PROVIDERS[name]
    return LLM(base_url, model, api_key or os.environ[key_env], extra)


PROVIDER = os.environ.get("LLM_PROVIDER", "deepseek")
MODEL = PROVIDERS[PROVIDER][1]
chat = from_provider(PROVIDER).chat
