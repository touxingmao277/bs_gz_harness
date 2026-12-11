"""使用本地 HTTP 服务验证完整流式调用链路。

测试服务模拟模型先调用 todo，再根据工具结果返回答案，用于验证请求
体中的 stream 参数、tool 消息传递、session 隔离和多轮追问。
"""

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent.model import OpenAICompatibleModel
from agent.runtime import Agent
from agent.storage import Storage


class HTTPFlowTests(unittest.TestCase):
    """覆盖真实 HTTP 传输边界的测试集合。"""

    def test_real_http_stream_tool_and_followup(self):
        # 用线程启动临时 HTTP 服务，避免依赖外部模型和网络。
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests.append(payload)
                if len(requests) == 1:
                    delta = {'tool_calls': [{'index': 0, 'id': 'c1', 'type': 'function', 'function': {'name': 'todo', 'arguments': '{"action":"add","text":"写周报"}'}}]}
                else:
                    delta = {'content': '已记录' if len(requests) == 2 else '写周报'}
                event = {'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]}
                body = ('data: ' + json.dumps(event, ensure_ascii=False) + '\n\ndata: [DONE]\n\n').encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as d:
                store = Storage(Path(d) / 'db')
                model = OpenAICompatibleModel('test-key', f'http://127.0.0.1:{server.server_port}/v1', 'test-model')
                agent = Agent(store, model)
                self.assertEqual(agent.chat('one', '记下写周报', on_text=lambda _: None), '已记录')
                self.assertEqual(agent.chat('one', '刚才记了什么', on_text=lambda _: None), '写周报')
                self.assertTrue(requests[0]['stream'])
                self.assertTrue(any(m['role'] == 'tool' and '写周报' in m['content'] for m in requests[1]['messages']))
                self.assertTrue(any(m.get('content') == '已记录' for m in requests[2]['messages']))
                self.assertEqual(store.messages('other'), [])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
