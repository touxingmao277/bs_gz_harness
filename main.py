import argparse
import os
import uuid
from agent.model import load_env, OpenAICompatibleModel
from agent.runtime import Agent
from agent.storage import Storage

def main():
    load_env()
    parser = argparse.ArgumentParser(description='最小 Agent 命令行')
    parser.add_argument('--session', help='继续指定会话；不指定则创建新会话')
    parser.add_argument('--list', action='store_true', help='列出已有会话')
    parser.add_argument('--trace', metavar='SESSION', help='查看会话工具日志')
    parser.add_argument('--db', default=os.getenv('AGENT_DB','data/agent.db'))
    args = parser.parse_args()
    store = Storage(args.db)
    if args.list:
        print('\n'.join(store.sessions()) or '暂无会话'); return
    if args.trace:
        import json
        print(json.dumps(store.trace(args.trace),ensure_ascii=False,indent=2)); return
    try:
        model = OpenAICompatibleModel(os.getenv('LLM_API_KEY'),os.getenv('LLM_BASE_URL','https://api.openai.com/v1'),os.getenv('LLM_MODEL'))
    except ValueError as exc:
        print(exc); return
    session = args.session or str(uuid.uuid4())
    print(f'会话: {session}\n输入 /quit 退出；下次使用 --session {session} 继续。')
    agent = Agent(store,model)
    while True:
        try: text = input('你: ').strip()
        except (EOFError,KeyboardInterrupt): print(); break
        if text == '/quit': break
        if not text: continue
        print('Agent: ', end='', flush=True)
        agent.chat(session,text,on_text=lambda part: print(part,end='',flush=True))
        print()

if __name__ == '__main__': main()
