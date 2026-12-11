"""模型配置和工具追问的集成测试。

这里仍使用脚本化模型和模拟 HTTP 异常，验证模块之间的数据流和错误边界，
不需要真实 API Key。
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from agent.model import load_env, OpenAICompatibleModel
from agent.runtime import Agent
from agent.storage import Storage

class Script:
    """按顺序返回模型响应，并记录传入的 context。"""
    def __init__(self, replies): self.replies=iter(replies); self.messages=[]
    def complete(self,messages,tools): self.messages.append(messages); return next(self.replies)

def call(tool, arguments, id='1'):
    """生成测试用的结构化工具调用响应。"""
    return {'content':None,'tool_calls':[{'id':id,'type':'function','function':{'name':tool,'arguments':arguments}}]}

class IntegrationTests(unittest.TestCase):
    def test_tool_followup_uses_persisted_todo(self):
        # 第一轮写入待办，后续追问通过工具读取同一个 session 的状态。
        with tempfile.TemporaryDirectory() as d:
            store=Storage(Path(d)/'db')
            model=Script([call('todo','{"action":"add","text":"写周报"}'),{'content':'已记录'},call('todo','{"action":"list"}'),{'content':'你要写周报'}])
            a=Agent(store,model)
            a.chat('one','记一下写周报')
            self.assertEqual(a.chat('one','我刚才要做什么？'),'你要写周报')
            self.assertIn('写周报',model.messages[-1][-1]['content'])
    def test_env_file_does_not_override_environment(self):
        # 系统环境变量优先于 .env 文件内容。
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'LLM_API_KEY':'existing'},clear=True):
            p=Path(d)/'.env'; p.write_text('LLM_API_KEY=local\nLLM_MODEL="example"\n',encoding='utf-8')
            load_env(p)
            self.assertEqual(os.environ['LLM_API_KEY'],'existing')
            self.assertEqual(os.environ['LLM_MODEL'],'example')
    def test_model_failure_is_reported_and_does_not_leak_key(self):
        # 接口失败要可见，但错误消息不能暴露密钥。
        with tempfile.TemporaryDirectory() as d:
            model=OpenAICompatibleModel('secret-value','https://example.invalid/v1','model')
            with patch('agent.model.request.urlopen',side_effect=__import__('urllib').error.HTTPError('url',401,'bad',{},None)):
                result=Agent(Storage(Path(d)/'db'),model).chat('a','hi')
            self.assertIn('401',result)
            self.assertNotIn('secret-value',result)

if __name__ == '__main__': unittest.main()
