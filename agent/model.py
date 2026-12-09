import json
import os
from pathlib import Path
from urllib import request, error

def load_env(path='.env'):
    path = Path(path)
    if not path.exists(): return
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line: continue
        key, value = line.split('=',1)
        key, value = key.strip(), value.strip()
        if value.startswith(('"',"'")) and len(value) >= 2 and value[-1] == value[0]: value = value[1:-1]
        if key: os.environ.setdefault(key,value)

class OpenAICompatibleModel:
    def __init__(self, api_key, base_url, model, timeout=60):
        if not api_key or not model: raise ValueError('请在 .env 中配置 LLM_API_KEY 和 LLM_MODEL')
        self.api_key, self.base_url, self.model, self.timeout = api_key, base_url.rstrip('/'), model, timeout
    def complete(self, messages, tools):
        data = json.dumps({'model':self.model,'messages':messages,'tools':tools,'tool_choice':'auto'},ensure_ascii=False).encode('utf-8')
        req = request.Request(self.base_url+'/chat/completions',data=data,headers={'Authorization':'Bearer '+self.api_key,'Content-Type':'application/json'},method='POST')
        try:
            with request.urlopen(req,timeout=self.timeout) as response: payload = json.load(response)
            message = payload['choices'][0]['message']
            return {'content':message.get('content'),'tool_calls':message.get('tool_calls') or [],'reasoning_content':message.get('reasoning_content')}
        except error.HTTPError as exc:
            raise RuntimeError(f'模型接口返回 HTTP {exc.code}') from exc
        except (KeyError,IndexError,TypeError,ValueError) as exc:
            raise RuntimeError('模型接口响应格式错误') from exc

    def stream(self, messages, tools):
        data = json.dumps({'model':self.model,'messages':messages,'tools':tools,'tool_choice':'auto','stream':True},ensure_ascii=False).encode('utf-8')
        req = request.Request(self.base_url+'/chat/completions',data=data,headers={'Authorization':'Bearer '+self.api_key,'Content-Type':'application/json','Accept':'text/event-stream'},method='POST')
        content = ''
        reasoning = ''
        calls = {}
        finished = False
        try:
            with request.urlopen(req,timeout=self.timeout) as response:
                data_lines = []
                for raw in response:
                    line = raw.decode('utf-8').rstrip('\r\n')
                    if line.startswith('data:'):
                        data_lines.append(line[5:].lstrip(' '))
                        continue
                    if line or not data_lines:
                        continue
                    data_text = '\n'.join(data_lines)
                    data_lines = []
                    if data_text == '[DONE]':
                        finished = True
                        break
                    payload = json.loads(data_text)
                    if payload.get('error'):
                        raise RuntimeError('模型接口返回流式错误')
                    for choice in payload.get('choices',[]):
                        if choice.get('index',0) != 0: continue
                        delta = choice.get('delta') or {}
                        reason_part = delta.get('reasoning_content')
                        if reason_part is not None:
                            if not isinstance(reason_part,str): raise ValueError('无效推理分片')
                            reasoning += reason_part
                        part = delta.get('content')
                        if part:
                            if not isinstance(part,str): raise ValueError('无效文本分片')
                            content += part
                            yield {'type':'text','text':part}
                        for item in delta.get('tool_calls') or []:
                            index = item['index']
                            call = calls.setdefault(index,{'id':'','type':'function','function':{'name':'','arguments':''}})
                            if item.get('id'): call['id'] += item['id']
                            if item.get('type'): call['type'] = item['type']
                            fn = item.get('function') or {}
                            for key in ('name','arguments'):
                                if fn.get(key): call['function'][key] += fn[key]
            if not finished: raise RuntimeError('模型流意外中断')
            yield {'type':'message','message':{'content':content or None,'tool_calls':[calls[i] for i in sorted(calls)],'reasoning_content':reasoning or None}}
        except error.HTTPError as exc:
            raise RuntimeError(f'模型接口返回 HTTP {exc.code}') from exc
        except (KeyError,TypeError,ValueError,UnicodeError) as exc:
            raise RuntimeError('模型流响应格式错误') from exc
