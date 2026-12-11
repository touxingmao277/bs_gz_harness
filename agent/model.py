"""大模型接口适配模块。

本文件只负责读取 .env 配置，并调用兼容 OpenAI Chat Completions 协议的
模型服务。Agent 的循环、工具执行和上下文管理都在其他模块中实现，

complete 用于一次性响应；stream 解析 Server-Sent Events，逐段返回文本，
同时把分片工具调用拼接成完整调用。
"""

import json
import os
from pathlib import Path
from urllib import error, request


def load_env(path=".env"):
    """读取简单的 .env 文件，不覆盖已有环境变量。"""
    env_path = Path(path)
    if not env_path.exists():
        return

    # 逐行解析最小 .env 格式，忽略空行和注释行。
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if value.startswith(('"', "'")) and len(value) >= 2 and value[-1] == value[0]:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


class OpenAICompatibleModel:
    """通过标准库 HTTP 客户端访问兼容 Chat Completions 的模型。"""

    def __init__(self, api_key, base_url, model, timeout=60):
        # 密钥和模型名由 .env 或系统环境变量提供。
        if not api_key or not model:
            raise ValueError("请在 .env 中配置 LLM_API_KEY 和 LLM_MODEL")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def complete(self, messages, tools):
        """发送普通请求，并提取答案、工具调用和公开推理字段。"""
        # 组装请求体
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
        }
        request_data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        # 构造 HTTP 请求
        http_request = request.Request(
            self.base_url + "/chat/completions",
            data=request_data,
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )

        # 发送并解析响应
        try:
            with request.urlopen(http_request, timeout=self.timeout) as response:
                response_data = json.load(response)
            message = response_data["choices"][0]["message"]
            return {
                "content": message.get("content"),
                "tool_calls": message.get("tool_calls") or [],
                "reasoning_content": message.get("reasoning_content"),
            }
        except error.HTTPError as exc:
            raise RuntimeError(f"模型接口返回 HTTP {exc.code}") from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError("模型接口响应格式错误") from exc

    def stream(self, messages, tools):
        """解析流式 SSE 响应，逐段返回文本或最终结构化消息。"""
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "stream": True,
        }
        request_data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        http_request = request.Request(
            self.base_url + "/chat/completions",
            data=request_data,
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
            method="POST",
        )

        # 累加器初始化
        content = ""
        reasoning = ""
        tool_calls = {}
        finished = False

        try:
            with request.urlopen(http_request, timeout=self.timeout) as response:
                # 逐行读取 SSE
                data_lines = []
                for raw_line in response:
                    line = raw_line.decode("utf-8").rstrip("\r\n")
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip(" "))
                        continue
                    if line or not data_lines:
                        continue

                    # 空行代表服务器推送事件结束，需要解析其中的数据内容。
                    data_text = "\n".join(data_lines)
                    data_lines = []
                    if data_text == "[DONE]":
                        finished = True
                        break

                    # 处理事件 JSON
                    event = json.loads(data_text)
                    if event.get("error"):
                        raise RuntimeError("模型接口返回流式错误")
                    for choice in event.get("choices", []):
                        # 忽略其它并行候选
                        if choice.get("index", 0) != 0:
                            continue
                        delta = choice.get("delta") or {}

                        # 处理推理内容
                        # 推理字段仅记录，不作为用户看到的回答内容。
                        reasoning_part = delta.get("reasoning_content")
                        if reasoning_part is not None:
                            if not isinstance(reasoning_part, str):
                                raise ValueError("无效推理分片")
                            reasoning += reasoning_part

                        # 处理文本内容
                        # 普通文本立即向上层返回，实现命令行流式显示。
                        text_part = delta.get("content")
                        if text_part:
                            if not isinstance(text_part, str):
                                raise ValueError("无效文本分片")
                            content += text_part
                            yield {"type": "text", "text": text_part}

                        # 处理工具调用分片
                        # 工具名称和参数可能被拆成多个 delta，按 index 拼接。
                        for item in delta.get("tool_calls") or []:
                            index = item["index"]
                            call = tool_calls.setdefault(
                                index,
                                {
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if item.get("id"):
                                call["id"] += item["id"]
                            if item.get("type"):
                                call["type"] = item["type"]
                            function = item.get("function") or {}
                            for key in ("name", "arguments"):
                                if function.get(key):
                                    call["function"][key] += function[key]

            # 流结束后的完整性校验与最终消息
            if not finished:
                raise RuntimeError("模型流意外中断")
            yield {
                "type": "message",
                "message": {
                    "content": content or None,
                    "tool_calls": [tool_calls[i] for i in sorted(tool_calls)],
                    "reasoning_content": reasoning or None,
                },
            }
        except error.HTTPError as exc:
            raise RuntimeError(f"模型接口返回 HTTP {exc.code}") from exc
        except (KeyError, TypeError, ValueError, UnicodeError) as exc:
            raise RuntimeError("模型流响应格式错误") from exc
