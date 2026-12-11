"""Agent 工具注册与执行模块。

本文件定义统一的工具注册机制：每个工具包含名称、描述和 JSON Schema，
这些信息会发送给模型，让模型自主决定是否调用以及如何填写参数。

当前工具集包含 calculator、模拟 search 和 todo。工具执行失败时
返回错误文本给模型，避免普通参数错误直接中断整个 Agent 循环。
"""

import ast
import json
import operator


class Tools:
    """保存工具定义，并根据模型的调用执行对应功能。"""

    def __init__(self, store):
        self.store = store

        # 工具 Schema 同时用于模型决策和 execute 方法的参数校验。
        self.definitions = [
            self.schema(
                "calculator",
                "安全计算数学表达式",
                {"expression": {"type": "string", "description": "数学表达式"}},
                ["expression"],
            ),
            self.schema(
                "search",
                "搜索模拟资料，结果并非实时网络搜索",
                {"query": {"type": "string"}},
                ["query"],
            ),
            self.schema(
                "todo",
                "管理当前会话的待办事项",
                {
                    "action": {
                        "type": "string",
                        "enum": ["add", "list", "complete", "delete"],
                    },
                    "text": {"type": "string"},
                    "id": {"type": "integer"},
                },
                ["action"],
            ),
        ]

    @staticmethod
    def schema(name, description, properties, required):
        """生成兼容 Chat Completions 的函数工具 Schema。"""
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    def execute(self, name, args, session):
        """校验参数并执行工具，错误统一转换为工具结果文本。"""
        try:
            # 从注册表查找工具，未知工具会进入统一错误处理。
            spec = next(
                # 生成器表达式
                item["function"]
                for item in self.definitions
                if item["function"]["name"] == name
            )
            if not isinstance(args, dict):
                raise ValueError("参数必须是对象")

            # 检查未知字段、必填字段、基础类型和枚举值。
            schema = spec["parameters"]
            if set(args) - set(schema["properties"]):
                raise ValueError("存在未知参数")
            for key in schema["required"]:
                if key not in args:
                    raise ValueError("缺少参数 " + key)
            for key, value in args.items():
                prop = schema["properties"][key]
                if prop["type"] == "string" and not isinstance(value, str):
                    raise ValueError(key + " 必须是字符串")
                if prop["type"] == "integer" and (
                    not isinstance(value, int) or isinstance(value, bool)
                ):
                    raise ValueError(key + " 必须是整数")
                if "enum" in prop and value not in prop["enum"]:
                    raise ValueError(key + " 不在允许范围")

            # calculator 和 search 不需要访问数据库。
            if name == "calculator":
                return str(calculate(args["expression"]))
            if name == "search":
                return "模拟搜索结果（非实时）：未收录与“" + args["query"] + "”相关的资料。"

            # todo 使用 session 作为数据隔离边界。
            action = args["action"]
            with self.store.connect() as database:
                if action == "add":
                    text = args.get("text", "").strip()
                    if not text:
                        raise ValueError("添加待办需要 text")
                    cursor = database.execute(
                        "INSERT INTO todos(session, text) VALUES (?, ?)",
                        (session, text),
                    )
                    return f"已添加待办 #{cursor.lastrowid}: {text}"

                if action in ("complete", "delete"):
                    if "id" not in args:
                        raise ValueError("操作待办需要 id")
                    sql = (
                        "UPDATE todos SET done = 1 WHERE session = ? AND id = ?"
                        if action == "complete"
                        else "DELETE FROM todos WHERE session = ? AND id = ?"
                    )
                    if not database.execute(sql, (session, args["id"])).rowcount:
                        raise ValueError("待办不存在")
                    return "操作成功"

                # list 返回 JSON，便于模型准确读取待办 ID 和完成状态。
                rows = database.execute(
                    "SELECT id, text, done FROM todos WHERE session = ? ORDER BY id",
                    (session,),
                ).fetchall()
                todos = [
                    {"id": row[0], "text": row[1], "done": bool(row[2])}
                    for row in rows
                ]
                return json.dumps(todos, ensure_ascii=False)
        except Exception as exc:
            # 工具错误作为结果反馈给模型，而不是让循环直接崩溃。
            return "工具错误: " + (str(exc) or "未知工具")


def calculate(expression):
    """使用受限 AST 计算表达式，拒绝函数调用和属性访问。"""
    if len(expression) > 200:
        raise ValueError("表达式过长")

    # 只允许基础算术运算符，实际运算交给标准库 operator。
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Mod: operator.mod,
    }

    def evaluate(node, depth=0):
        """递归计算 AST 节点，并限制嵌套深度和数值范围。"""
        if depth > 20:
            raise ValueError("表达式过于复杂")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if abs(node.value) > 1e100:
                raise ValueError("数值过大")
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            result = operators[type(node.op)](
                evaluate(node.left, depth + 1),
                evaluate(node.right, depth + 1),
            )
            if abs(result) > 1e100:
                raise ValueError("结果过大")
            return result
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand, depth + 1)
            return value if isinstance(node.op, ast.UAdd) else -value
        raise ValueError("不支持的表达式")

    # eval 模式只解析单个表达式，不接受多条语句。
    return evaluate(ast.parse(expression, mode="eval").body)


def registry(store):
    """创建绑定指定 Storage 实例的工具注册表。"""
    return Tools(store)
