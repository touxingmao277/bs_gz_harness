"""流式模型适配器和流式 Agent 输出测试。

测试用内存中的 SSE 字节流模拟服务端，覆盖文本分片、推理字段、工具
参数拼接和中断处理，不需要真实网络服务。
"""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from agent.model import OpenAICompatibleModel
from agent.runtime import Agent
from agent.storage import Storage


def sse(*events):
    """把多个 JSON 事件编码成最小 SSE 响应。"""
    return io.BytesIO(b''.join(('data: '+json.dumps(e,ensure_ascii=False)+'\n\n').encode() for e in events)+b'data: [DONE]\n\n')

def chunk(delta, finish=None):
    """构造兼容 Chat Completions 的单个流式事件。"""
    return {'choices':[{'index':0,'delta':delta,'finish_reason':finish}]}

class StreamingTests(unittest.TestCase):
    """覆盖流式文本和工具调用解析的测试集合。"""

    def test_reasoning_fragments_are_extracted_separately(self):
        # 推理字段要单独累计，不能混入用户看到的答案。
        response=sse(chunk({'reasoning_content':'先计算'}),chunk({'reasoning_content':'再回答'}),chunk({'content':'5'}),chunk({},'stop'))
        model=OpenAICompatibleModel('key','https://example.invalid/v1','model')
        with patch('agent.model.request.urlopen',return_value=response):
            events=list(model.stream([],[]))
        self.assertEqual(events[-1]['message']['reasoning_content'],'先计算再回答')
        self.assertEqual([e['text'] for e in events if e['type']=='text'],['5'])

    def test_reasoning_is_saved_in_trace_not_mixed_into_answer(self):
        # Runtime 只把公开推理字段写入日志，不把它加入最终回答。
        response=sse(chunk({'reasoning_content':'使用计算器'}),chunk({'content':'5'}),chunk({},'stop'))
        with tempfile.TemporaryDirectory() as d, patch('agent.model.request.urlopen',return_value=response):
            store=Storage(Path(d)/'db'); output=[]
            result=Agent(store,OpenAICompatibleModel('key','https://example.invalid/v1','model')).chat('a','hi',on_text=output.append)
            self.assertEqual(result,'5')
            self.assertEqual(output,['5'])
            self.assertEqual(store.trace('a')[0]['reasoning_content'],'使用计算器')
    def test_model_streams_text_before_response_ends(self):
        # 文本分片应在 [DONE] 之前就能被上层读取。
        response=sse(chunk({'content':'你好'}),chunk({'content':'世界'}),chunk({},'stop'))
        model=OpenAICompatibleModel('key','https://example.invalid/v1','model')
        with patch('agent.model.request.urlopen',return_value=response) as urlopen:
            events=iter(model.stream([],[]))
            self.assertEqual(next(events),{'type':'text','text':'你好'})
            self.assertEqual(next(events),{'type':'text','text':'世界'})
            self.assertEqual(next(events)['message']['content'],'你好世界')
            self.assertTrue(json.loads(urlopen.call_args.args[0].data)['stream'])
    def test_tool_fragments_are_assembled_and_followup_streamed(self):
        # 工具参数分片拼接完成后执行工具，再流式输出最终答案。
        first=sse(chunk({'tool_calls':[{'index':0,'id':'call_1','type':'function','function':{'name':'calculator','arguments':'{"expression":'}}]}),chunk({'tool_calls':[{'index':0,'function':{'arguments':'"2+3"}'}}]}),chunk({},'tool_calls'))
        second=sse(chunk({'content':'结果'}),chunk({'content':'是5'}),chunk({},'stop'))
        with tempfile.TemporaryDirectory() as d, patch('agent.model.request.urlopen',side_effect=[first,second]):
            store=Storage(Path(d)/'db'); model=OpenAICompatibleModel('key','https://example.invalid/v1','model')
            output=[]; result=Agent(store,model).chat('a','计算',on_text=output.append)
            self.assertEqual(output,['结果','是5'])
            self.assertEqual(result,'结果是5')
            self.assertEqual(store.trace('a')[0]['result'],'5')
            self.assertEqual(store.messages('a')[-1]['content'],'结果是5')
    def test_truncated_stream_reports_error_and_preserves_partial(self):
        # 流中断时保留已经输出的文本，并返回可见错误。
        response=io.BytesIO(('data: '+json.dumps(chunk({'content':'部分'}),ensure_ascii=False)+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d, patch('agent.model.request.urlopen',return_value=response):
            store=Storage(Path(d)/'db'); output=[]
            result=Agent(store,OpenAICompatibleModel('key','https://example.invalid/v1','model')).chat('a','hi',on_text=output.append)
            self.assertIn('错误',result)
            self.assertEqual(output[0],'部分')
            self.assertIn('部分',store.messages('a')[-1]['content'])
            self.assertIn('错误',store.messages('a')[-1]['content'])

if __name__ == '__main__': unittest.main()
