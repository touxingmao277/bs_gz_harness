"""Agent 核心运行时模块。

本文件实现最小 Agent Runtime 的完整循环：保存用户输入、把当前会话
组装成 context、请求模型、解析最终答案或工具调用、执行工具，再把工具
结果交回模型。它还负责最大轮次限制、基础上下文压缩和流式文本回调。

设计上不保存模型的隐藏思考过程到 context；如果服务公开返回
reasoning_content，则只写入 trace，避免把不稳定的推理字段当作长期事实。
"""

import json
from .tools import registry

SYSTEM = '你是一个有帮助的助手。根据用户请求使用提供的工具；待办属于当前会话。工具返回错误时应如实说明或修正参数。模拟搜索不是真实搜索，不要编造搜索结果。'

class Agent:
    """协调模型、工具和 Storage 的核心运行时。"""

    def __init__(self, store, model, max_steps=8, context_chars=12000):
        # max_steps 限制一次用户请求的工具循环，context_chars 控制压缩阈值。
        self.store, self.model, self.max_steps, self.context_chars = store, model, max_steps, context_chars
        self.tools = registry(store)

    def context(self, session):
        """生成一个 session 的模型上下文，必要时压缩旧对话。"""
        history = self.store.messages(session)
        if sum(len(json.dumps(m,ensure_ascii=False)) for m in history) <= self.context_chars:
            return [{'role':'system','content':SYSTEM}] + history

        # 以用户消息开始分组，保证工具调用和工具结果不会被拆到不同上下文中。
        turns = []
        for m in history:
            if m['role'] == 'user' or not turns: turns.append([])
            turns[-1].append(m)
        selected = []
        size = 0
        for turn in reversed(turns):
            length = len(json.dumps(turn,ensure_ascii=False))
            if selected and size + length > self.context_chars: break
            selected.insert(0,turn); size += length
        omitted = turns[:len(turns)-len(selected)]
        # 对被压缩内容做有限的提取式摘要；完整历史仍保存在本地数据库中。
        snippets = []
        for turn in omitted:
            for m in turn:
                if m['role'] in ('user','assistant') and isinstance(m.get('content'),str) and m['content']:
                    snippets.append(m['role']+': '+m['content'][:160])
        summary = '\n'.join(snippets)[-2000:]
        result = [{'role':'system','content':SYSTEM}]
        if omitted: result.append({'role':'system','content':'历史摘要（较早内容，可能不完整）：\n'+summary})
        return result + [m for turn in selected for m in turn]
    def chat(self, session, text, on_text=None):
        """处理一次用户输入，并返回最终文本；输出回调用于流式显示。"""
        if not session.strip() or not text.strip(): raise ValueError('会话和输入不能为空')
        # 先保存用户输入，使本次模型请求也能看到当前问题。
        self.store.append(session, {'role':'user','content':text})

        # 每轮模型决策都可能直接回答，也可能产生一个或多个工具调用。
        for _ in range(self.max_steps):
            partial = '' # 流式已输出累积
            try:
                if on_text is not None and hasattr(self.model, 'stream'):
                    # 流式模式即时回调文本，工具调用则等所有分片拼接完成后执行。
                    response = None
                    for event in self.model.stream(self.context(session),self.tools.definitions):
                        if event['type'] == 'text':
                            partial += event['text']
                            on_text(event['text'])
                        elif event['type'] == 'message': response = event['message']
                else:
                    # 没有流式回调时，使用普通的完整响应接口。
                    response = self.model.complete(self.context(session),self.tools.definitions)
                    if on_text is not None and response.get('content'):
                        partial = response['content']
                        on_text(partial)
                # 校验响应字段
                if not isinstance(response,dict): raise ValueError('模型响应格式错误')
                calls = response.get('tool_calls') or []
                content = response.get('content')
                reasoning = response.get('reasoning_content')
                if not isinstance(calls,list) or (content is not None and not isinstance(content,str)): raise ValueError('模型响应格式错误')
                if reasoning is not None and not isinstance(reasoning,str): raise ValueError('模型推理字段格式错误')
                # 推理内容只进 trace
                if reasoning: self.store.log(session,{'reasoning_content':reasoning})

                if not calls:
                    # 没有工具调用表示模型已经完成本轮任务。
                    if not content: raise ValueError('模型返回空答案')
                    self.store.append(session,{'role':'assistant','content':content})
                    return content
                
                for call in calls:
                    # 校验工具调用字段
                    if not isinstance(call,dict) or not isinstance(call.get('id'),str) or not isinstance(call.get('function'),dict) or not isinstance(call['function'].get('name'),str) or not isinstance(call['function'].get('arguments'),str): raise ValueError('工具调用格式错误')
                self.store.append(session,{'role':'assistant','content':content,'tool_calls':calls})
                for call in calls:
                    # 解析参数、执行工具，并把结果作为工具消息加入下一轮上下文。
                    function = call['function']
                    name = function['name']
                    try: args = json.loads(function['arguments'])
                    except (ValueError,TypeError): args = None
                    result = '工具错误: 参数不是有效 JSON' if args is None else self.tools.execute(name,args,session)
                    self.store.log(session,{'tool':name,'arguments':args,'result':result})
                    self.store.append(session,{'role':'tool','tool_call_id':call['id'],'content':result})
            except Exception as exc:
                # 模型协议错误、网络错误或流中断都转换成用户可见结果。
                message = '模型或运行错误：'+str(exc)
                output = (partial + '\n' if partial else '') + message # 拼接已输出部分
                if on_text is not None: on_text(('\n' if partial else '') + message) # 回调前端
                self.store.append(session,{'role':'assistant','content':output})
                return output
        # 超过最大轮次限制时，返回错误给用户，而不是无限循环。
        message = '已达到工具调用轮次上限，请缩小请求范围后重试。'
        if on_text is not None: on_text(message)
        self.store.append(session,{'role':'assistant','content':message})
        return message
