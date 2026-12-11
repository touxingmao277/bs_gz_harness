"""Agent Runtime 的核心行为测试。

测试使用脚本化模型，不访问真实网络，重点验证工具循环、会话隔离、
持久化、上下文压缩和错误处理。
"""

import tempfile
import unittest
from pathlib import Path

from agent.runtime import Agent
from agent.storage import Storage
from agent.tools import registry

class ScriptedModel:
    """按预先安排的响应模拟模型，便于精确控制每一轮决策。"""
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []
    def complete(self, messages, tools):
        self.calls.append((messages, tools))
        return next(self.replies)

class AgentTests(unittest.TestCase):
    """覆盖核心 Agent 行为的测试集合。"""

    def setUp(self):
        # 每个测试使用独立临时数据库，避免测试之间共享状态。
        self.temp = tempfile.TemporaryDirectory()
        self.store = Storage(Path(self.temp.name) / 'test.db')
    def tearDown(self):
        self.temp.cleanup()
    def test_tool_loop_and_followup(self):
        # 第一轮调用计算器，第二个问题读取之前的公开答案。
        model = ScriptedModel([
            {'content': None, 'tool_calls': [{'id':'1','type':'function','function':{'name':'calculator','arguments':'{"expression":"2+3"}'}}]},
            {'content': '结果是 5'}, {'content': '之前结果是 5'}])
        agent = Agent(self.store, model)
        self.assertEqual(agent.chat('a', '计算 2+3'), '结果是 5')
        self.assertEqual(agent.chat('a', '刚才是多少？'), '之前结果是 5')
        self.assertTrue(any(m.get('role') == 'tool' and '5' in m['content'] for m in model.calls[1][0]))
        self.assertTrue(any(m.get('content') == '结果是 5' for m in model.calls[2][0]))
    def test_session_isolation_and_persistence(self):
        # 同一个数据库中的不同 session 必须互相隔离，并能重启后读取。
        tools = registry(self.store)
        tools.execute('todo', {'action':'add','text':'窗口一'}, 'a')
        self.assertIn('窗口一', tools.execute('todo', {'action':'list'}, 'a'))
        self.assertNotIn('窗口一', tools.execute('todo', {'action':'list'}, 'b'))
        self.assertIn('窗口一', registry(Storage(self.store.path)).execute('todo', {'action':'list'}, 'a'))
    def test_tool_errors_and_calculator_safety(self):
        # 不允许危险表达式、未知工具或缺少必填参数静默成功。
        tools = registry(self.store)
        self.assertIn('错误', tools.execute('calculator', {'expression':'__import__("os")'}, 'a'))
        self.assertIn('错误', tools.execute('missing', {}, 'a'))
        self.assertIn('错误', tools.execute('todo', {'action':'add'}, 'a'))
    def test_max_rounds_and_trace(self):
        # 模型持续调用工具时应停止，并留下每次工具执行日志。
        call = {'content':None,'tool_calls':[{'id':'1','type':'function','function':{'name':'search','arguments':'{"query":"x"}'}}]}
        agent = Agent(self.store, ScriptedModel([call, call]), max_steps=2)
        self.assertIn('上限', agent.chat('a', 'search'))
        self.assertEqual(len(self.store.trace('a')), 2)
    def test_context_compression_keeps_recent_and_isolated(self):
        # 超长历史保留摘要和最近问题，其他 session 不得被带入。
        model = ScriptedModel([{'content':f'answer {i}'} for i in range(6)])
        agent = Agent(self.store, model, context_chars=400)
        for i in range(6): agent.chat('a', f'question {i} ' + 'x' * 150)
        self.assertTrue(any('历史摘要' in (m.get('content') or '') for m in model.calls[-1][0]))
        self.assertTrue(any('question 5' in (m.get('content') or '') for m in model.calls[-1][0]))
        self.assertEqual(self.store.messages('b'), [])
    def test_invalid_json_tool_arguments_reported_to_model(self):
        # 无效参数应作为工具错误反馈给模型，而不是直接崩溃。
        model = ScriptedModel([{'content':None,'tool_calls':[{'id':'bad','type':'function','function':{'name':'todo','arguments':'{'}}]}, {'content':'参数错误'}])
        self.assertEqual(Agent(self.store, model).chat('a','待办'), '参数错误')
        self.assertIn('错误', model.calls[1][0][-1]['content'])

if __name__ == '__main__': unittest.main()
