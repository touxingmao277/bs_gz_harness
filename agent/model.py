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
            return {'content':message.get('content'),'tool_calls':message.get('tool_calls') or []}
        except error.HTTPError as exc:
            raise RuntimeError(f'模型接口返回 HTTP {exc.code}') from exc
        except (KeyError,IndexError,TypeError,ValueError) as exc:
            raise RuntimeError('模型接口响应格式错误') from exc
