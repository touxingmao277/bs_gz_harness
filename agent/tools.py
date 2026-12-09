import ast
import json
import operator

class Tools:
    def __init__(self, store):
        self.store = store
        self.definitions = [
            self.schema('calculator','安全计算数学表达式',{'expression':{'type':'string','description':'数学表达式'}},['expression']),
            self.schema('search','搜索模拟资料，结果并非实时网络搜索',{'query':{'type':'string'}},['query']),
            self.schema('todo','管理当前会话的待办事项',{'action':{'type':'string','enum':['add','list','complete','delete']},'text':{'type':'string'},'id':{'type':'integer'}},['action'])]
    @staticmethod
    def schema(name, description, properties, required):
        return {'type':'function','function':{'name':name,'description':description,'parameters':{'type':'object','properties':properties,'required':required,'additionalProperties':False}}}
    def execute(self, name, args, session):
        try:
            spec = next(x['function'] for x in self.definitions if x['function']['name'] == name)
            if not isinstance(args, dict): raise ValueError('参数必须是对象')
            schema = spec['parameters']
            if set(args) - set(schema['properties']): raise ValueError('存在未知参数')
            for key in schema['required']:
                if key not in args: raise ValueError('缺少参数 '+key)
            for key, value in args.items():
                prop = schema['properties'][key]
                if prop['type'] == 'string' and not isinstance(value,str): raise ValueError(key+' 必须是字符串')
                if prop['type'] == 'integer' and (not isinstance(value,int) or isinstance(value,bool)): raise ValueError(key+' 必须是整数')
                if 'enum' in prop and value not in prop['enum']: raise ValueError(key+' 不在允许范围')
            if name == 'calculator': return str(calculate(args['expression']))
            if name == 'search': return '模拟搜索结果（非实时）：未收录与“'+args['query']+'”相关的资料。'
            action = args['action']
            with self.store.connect() as db:
                if action == 'add':
                    text = args.get('text','').strip()
                    if not text: raise ValueError('添加待办需要 text')
                    cursor = db.execute('INSERT INTO todos(session,text) VALUES (?,?)',(session,text))
                    return f'已添加待办 #{cursor.lastrowid}: {text}'
                if action in ('complete','delete'):
                    if 'id' not in args: raise ValueError('操作待办需要 id')
                    sql = 'UPDATE todos SET done=1 WHERE session=? AND id=?' if action == 'complete' else 'DELETE FROM todos WHERE session=? AND id=?'
                    if not db.execute(sql,(session,args['id'])).rowcount: raise ValueError('待办不存在')
                    return '操作成功'
                rows = db.execute('SELECT id,text,done FROM todos WHERE session=? ORDER BY id',(session,)).fetchall()
                return json.dumps([{'id':r[0],'text':r[1],'done':bool(r[2])} for r in rows],ensure_ascii=False)
        except (Exception) as exc:
            return '工具错误: '+ (str(exc) or '未知工具')

def calculate(expression):
    if len(expression) > 200: raise ValueError('表达式过长')
    ops = {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Mod:operator.mod}
    def evaluate(node, depth=0):
        if depth > 20: raise ValueError('表达式过于复杂')
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            if abs(node.value) > 1e100: raise ValueError('数值过大')
            return node.value
        if isinstance(node,ast.BinOp) and type(node.op) in ops:
            result = ops[type(node.op)](evaluate(node.left,depth+1),evaluate(node.right,depth+1))
            if abs(result) > 1e100: raise ValueError('结果过大')
            return result
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            value = evaluate(node.operand,depth+1)
            return value if isinstance(node.op,ast.UAdd) else -value
        raise ValueError('不支持的表达式')
    return evaluate(ast.parse(expression,mode='eval').body)

def registry(store): return Tools(store)
