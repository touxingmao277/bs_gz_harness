"""命令行入口模块。

本文件负责读取配置、创建 Storage 和模型适配器，并提供一个最小交互式
命令行。业务循环在 agent.runtime.Agent 中，命令行只负责输入、输出以及
会话和日志查询参数，因此也可以很容易替换成 Web 或桌面界面。
"""

import argparse
import json
import os
import uuid
from agent.model import load_env, OpenAICompatibleModel
from agent.runtime import Agent
from agent.storage import Storage

def main():
    """解析命令行参数并启动交互循环。"""
    # 先加载 .env，再读取命令行和环境配置。
    load_env()
    parser = argparse.ArgumentParser(description='最小 Agent 命令行')
    parser.add_argument('--session', help='继续指定会话；不指定则创建新会话')
    parser.add_argument('--list', action='store_true', help='列出已有会话')
    parser.add_argument('--trace', metavar='SESSION', help='查看会话工具日志')
    parser.add_argument('--db', default=os.getenv('AGENT_DB','data/agent.db'))
    args = parser.parse_args()
    # 数据存储对象会自动创建数据库目录和数据表。
    store = Storage(args.db)
    if args.list:
        # 只查询会话列表时不需要初始化模型。
        print('\n'.join(store.sessions()) or '暂无会话')
        return
    if args.trace:
        # 日志用于查看工具调用和模型公开推理字段。
        print(json.dumps(store.trace(args.trace), ensure_ascii=False, indent=2))
        return
    # 创建模型
    try:
        model = OpenAICompatibleModel(os.getenv('LLM_API_KEY'),os.getenv('LLM_BASE_URL','https://api.openai.com/v1'),os.getenv('LLM_MODEL'))
    except ValueError as exc:
        print(exc); return
    session = args.session or str(uuid.uuid4())
    print(f'会话: {session}\n输入 /quit 退出；下次使用 --session {session} 继续。')
    agent = Agent(store,model)
    while True:
        # 一次输入对应一次智能体运行时调用，文本由回调逐段打印。
        try: text = input('你: ').strip()
        except (EOFError,KeyboardInterrupt): print(); break
        if text == '/quit': break
        if not text: continue
        print('Agent: ', end='', flush=True)
        agent.chat(session,text,on_text=lambda part: print(part,end='',flush=True))
        print()

if __name__ == '__main__': main()
