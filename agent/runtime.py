import json
from .tools import registry

SYSTEM = '你是一个有帮助的助手。根据用户请求使用提供的工具；待办属于当前会话。工具返回错误时应如实说明或修正参数。模拟搜索不是真实搜索，不要编造搜索结果。'

class Agent:
    def __init__(self, store, model, max_steps=8, context_chars=12000):
        self.store, self.model, self.max_steps, self.context_chars = store, model, max_steps, context_chars
        self.tools = registry(store)
    def context(self, session):
        history = self.store.messages(session)
        if sum(len(json.dumps(m,ensure_ascii=False)) for m in history) <= self.context_chars:
            return [{'role':'system','content':SYSTEM}] + history
        # Preserve whole turns, including their tool messages; never orphan tool calls.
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
        # Extractive and bounded; full history remains available in SQLite.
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
        if not session.strip() or not text.strip(): raise ValueError('会话和输入不能为空')
        self.store.append(session, {'role':'user','content':text})
        for _ in range(self.max_steps):
            partial = ''
            try:
                if on_text is not None and hasattr(self.model, 'stream'):
                    response = None
                    for event in self.model.stream(self.context(session),self.tools.definitions):
                        if event['type'] == 'text':
                            partial += event['text']
                            on_text(event['text'])
                        elif event['type'] == 'message': response = event['message']
                else:
                    response = self.model.complete(self.context(session),self.tools.definitions)
                    if on_text is not None and response.get('content'):
                        partial = response['content']
                        on_text(partial)
                if not isinstance(response,dict): raise ValueError('模型响应格式错误')
                calls = response.get('tool_calls') or []
                content = response.get('content')
                reasoning = response.get('reasoning_content')
                if not isinstance(calls,list) or (content is not None and not isinstance(content,str)): raise ValueError('模型响应格式错误')
                if reasoning is not None and not isinstance(reasoning,str): raise ValueError('模型推理字段格式错误')
                if reasoning: self.store.log(session,{'reasoning_content':reasoning})
                if not calls:
                    if not content: raise ValueError('模型返回空答案')
                    self.store.append(session,{'role':'assistant','content':content})
                    return content
                for call in calls:
                    if not isinstance(call,dict) or not isinstance(call.get('id'),str) or not isinstance(call.get('function'),dict) or not isinstance(call['function'].get('name'),str) or not isinstance(call['function'].get('arguments'),str): raise ValueError('工具调用格式错误')
                self.store.append(session,{'role':'assistant','content':content,'tool_calls':calls})
                for call in calls:
                    function = call['function']; name = function['name']
                    try: args = json.loads(function['arguments'])
                    except (ValueError,TypeError): args = None
                    result = '工具错误: 参数不是有效 JSON' if args is None else self.tools.execute(name,args,session)
                    self.store.log(session,{'tool':name,'arguments':args,'result':result})
                    self.store.append(session,{'role':'tool','tool_call_id':call['id'],'content':result})
            except Exception as exc:
                message = '模型或运行错误：'+str(exc)
                output = (partial + '\n' if partial else '') + message
                if on_text is not None: on_text(('\n' if partial else '') + message)
                self.store.append(session,{'role':'assistant','content':output})
                return output
        message = '已达到工具调用轮次上限，请缩小请求范围后重试。'
        if on_text is not None: on_text(message)
        self.store.append(session,{'role':'assistant','content':message})
        return message
