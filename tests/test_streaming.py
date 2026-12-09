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
    return io.BytesIO(b''.join(('data: '+json.dumps(e,ensure_ascii=False)+'\n\n').encode() for e in events)+b'data: [DONE]\n\n')

def chunk(delta, finish=None):
    return {'choices':[{'index':0,'delta':delta,'finish_reason':finish}]}

class StreamingTests(unittest.TestCase):
    def test_reasoning_fragments_are_extracted_separately(self):
        response=sse(chunk({'reasoning_content':'先计算'}),chunk({'reasoning_content':'再回答'}),chunk({'content':'5'}),chunk({},'stop'))
        model=OpenAICompatibleModel('key','https://example.invalid/v1','model')
        with patch('agent.model.request.urlopen',return_value=response):
            events=list(model.stream([],[]))
        self.assertEqual(events[-1]['message']['reasoning_content'],'先计算再回答')
        self.assertEqual([e['text'] for e in events if e['type']=='text'],['5'])

    def test_reasoning_is_saved_in_trace_not_mixed_into_answer(self):
        response=sse(chunk({'reasoning_content':'使用计算器'}),chunk({'content':'5'}),chunk({},'stop'))
        with tempfile.TemporaryDirectory() as d, patch('agent.model.request.urlopen',return_value=response):
            store=Storage(Path(d)/'db'); output=[]
            result=Agent(store,OpenAICompatibleModel('key','https://example.invalid/v1','model')).chat('a','hi',on_text=output.append)
            self.assertEqual(result,'5')
            self.assertEqual(output,['5'])
            self.assertEqual(store.trace('a')[0]['reasoning_content'],'使用计算器')
    def test_model_streams_text_before_response_ends(self):
        response=sse(chunk({'content':'你好'}),chunk({'content':'世界'}),chunk({},'stop'))
        model=OpenAICompatibleModel('key','https://example.invalid/v1','model')
        with patch('agent.model.request.urlopen',return_value=response) as urlopen:
            events=iter(model.stream([],[]))
            self.assertEqual(next(events),{'type':'text','text':'你好'})
            self.assertEqual(next(events),{'type':'text','text':'世界'})
            self.assertEqual(next(events)['message']['content'],'你好世界')
            self.assertTrue(json.loads(urlopen.call_args.args[0].data)['stream'])
    def test_tool_fragments_are_assembled_and_followup_streamed(self):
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
        response=io.BytesIO(('data: '+json.dumps(chunk({'content':'部分'}),ensure_ascii=False)+'\n\n').encode())
        with tempfile.TemporaryDirectory() as d, patch('agent.model.request.urlopen',return_value=response):
            store=Storage(Path(d)/'db'); output=[]
            result=Agent(store,OpenAICompatibleModel('key','https://example.invalid/v1','model')).chat('a','hi',on_text=output.append)
            self.assertIn('错误',result)
            self.assertEqual(output[0],'部分')
            self.assertIn('部分',store.messages('a')[-1]['content'])
            self.assertIn('错误',store.messages('a')[-1]['content'])

if __name__ == '__main__': unittest.main()
