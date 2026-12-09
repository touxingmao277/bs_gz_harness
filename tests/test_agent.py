import tempfile
import unittest
from pathlib import Path

from agent.runtime import Agent
from agent.storage import Storage
from agent.tools import registry

class ScriptedModel:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []
    def complete(self, messages, tools):
        self.calls.append((messages, tools))
        return next(self.replies)

class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Storage(Path(self.temp.name) / 'test.db')
    def tearDown(self):
        self.temp.cleanup()
    def test_tool_loop_and_followup(self):
        model = ScriptedModel([
            {'content': None, 'tool_calls': [{'id':'1','type':'function','function':{'name':'calculator','arguments':'{"expression":"2+3"}'}}]},
            {'content': '结果是 5'}, {'content': '之前结果是 5'}])
        agent = Agent(self.store, model)
        self.assertEqual(agent.chat('a', '计算 2+3'), '结果是 5')
        self.assertEqual(agent.chat('a', '刚才是多少？'), '之前结果是 5')
        self.assertTrue(any(m.get('role') == 'tool' and '5' in m['content'] for m in model.calls[1][0]))
        self.assertTrue(any(m.get('content') == '结果是 5' for m in model.calls[2][0]))
    def test_session_isolation_and_persistence(self):
        tools = registry(self.store)
        tools.execute('todo', {'action':'add','text':'窗口一'}, 'a')
        self.assertIn('窗口一', tools.execute('todo', {'action':'list'}, 'a'))
        self.assertNotIn('窗口一', tools.execute('todo', {'action':'list'}, 'b'))
        self.assertIn('窗口一', registry(Storage(self.store.path)).execute('todo', {'action':'list'}, 'a'))
    def test_tool_errors_and_calculator_safety(self):
        tools = registry(self.store)
        self.assertIn('错误', tools.execute('calculator', {'expression':'__import__("os")'}, 'a'))
        self.assertIn('错误', tools.execute('missing', {}, 'a'))
        self.assertIn('错误', tools.execute('todo', {'action':'add'}, 'a'))
    def test_max_rounds_and_trace(self):
        call = {'content':None,'tool_calls':[{'id':'1','type':'function','function':{'name':'search','arguments':'{"query":"x"}'}}]}
        agent = Agent(self.store, ScriptedModel([call, call]), max_steps=2)
        self.assertIn('上限', agent.chat('a', 'search'))
        self.assertEqual(len(self.store.trace('a')), 2)
    def test_context_compression_keeps_recent_and_isolated(self):
        model = ScriptedModel([{'content':f'answer {i}'} for i in range(6)])
        agent = Agent(self.store, model, context_chars=400)
        for i in range(6): agent.chat('a', f'question {i} ' + 'x' * 150)
        self.assertTrue(any('历史摘要' in (m.get('content') or '') for m in model.calls[-1][0]))
        self.assertTrue(any('question 5' in (m.get('content') or '') for m in model.calls[-1][0]))
        self.assertEqual(self.store.messages('b'), [])
    def test_invalid_json_tool_arguments_reported_to_model(self):
        model = ScriptedModel([{'content':None,'tool_calls':[{'id':'bad','type':'function','function':{'name':'todo','arguments':'{'}}]}, {'content':'参数错误'}])
        self.assertEqual(Agent(self.store, model).chat('a','待办'), '参数错误')
        self.assertIn('错误', model.calls[1][0][-1]['content'])

if __name__ == '__main__': unittest.main()
