"""Model-driven tool calling loop. The model chooses; Python validates and executes."""
import json
import re

import system_tools

MAX_STEPS = 4
MAX_RESULT = 2000
DIRECT_READ_TOOLS = {'fs.read', 'fs.list', 'fs.glob', 'fs.grep', 'fs.analyze', 'fs.count',
                     'web.fetch', 'web.search', 'todo.read', 'host.temperature', 'host.memory',
                     'host.disk', 'host.cpu', 'host.network', 'host.system',
                     'host.datetime', 'git.status', 'git.diff', 'git.log', 'git.branch'}
DIRECT_TOOLS = DIRECT_READ_TOOLS | {'sandbox.run', 'shell.run', 'fs.write',
                                    'fs.edit', 'fs.delete', 'git.add', 'git.commit',
                                    'git.push', 'git.pull', 'script.save'}
_NON_SIMPLE = ('resume', 'resumen', 'resumir', 'resumelo', 'resumelos', 'resumela',
               'resumelas', 'explica', 'explicar', 'analiza', 'analizar', 'compara',
               'comparar', 'interpreta', 'interpretar', 'por que', 'porque', 'luego',
               'despues', 'y ejecuta', 'y prueba', 'y corre', 'a continuacion',
               'tambien')


def _simple_task(task):
    value = system_tools._fold(task)
    return not system_tools._has(value, _NON_SIMPLE)


def _bad_final(value, steps, last_result):
    text = (value or '').strip()
    if not text:
        return True
    tools = {step['tool'] for step in steps}
    if text in tools:
        return True
    if text.startswith('{"tool"') or text.startswith('{"final"'):
        return True
    if '[contenido' in text or '<contenido' in text:
        return True
    return False


def _extract_json(text):
    if not isinstance(text, str):
        return None
    value = text.strip()
    value = re.sub(r'^```(?:json)?\s*', '', value, flags=re.IGNORECASE)
    value = re.sub(r'\s*```$', '', value)
    start = value.find('{')
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(value)):
        char = value[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(value[start:index + 1])
                except ValueError:
                    return None
    return None


def parse_action(text):
    value = _extract_json(text)
    if not isinstance(value, dict):
        return None
    if isinstance(value.get('final'), str):
        return {'final': value['final']}
    tool = value.get('tool')
    args = value.get('args', {})
    if not isinstance(tool, str) or not isinstance(args, dict):
        return None
    return {'tool': tool, 'args': args}


def _args_text(spec):
    args = spec.get('args') or {}
    if not args:
        return 'sin argumentos'
    return ', '.join(f'{key}: {value}' for key, value in args.items())


def system_prompt(project, tools):
    lines = [
        'Eres el planificador de Genesys Desktop Agent. Elige una herramienta o da una respuesta final.',
        'Responde SIEMPRE con un único objeto JSON, sin markdown ni explicaciones.',
        'Para usar una herramienta: {"tool":"nombre","args":{...}}',
        'Para responder al usuario: {"final":"texto"}',
        'No inventes resultados: usa una herramienta y espera su resultado.',
        'No repitas una herramienta que ya devolvió un resultado suficiente.',
        'Usa rutas relativas dentro del proyecto y no salgas de la carpeta seleccionada.',
        'Las escrituras, borrados, comandos y accesos web pedirán confirmación al usuario.',
        'Máximo 4 pasos. Responde en español.',
        'Ejemplo 1: petición «lee el archivo a.txt»',
        '  {"tool":"fs.read","args":{"path":"a.txt"}}',
        '  Resultado: contiene 42.',
        '  {"final":"El archivo contiene 42."}',
        'Ejemplo 2: petición «lista los archivos»',
        '  {"tool":"fs.list","args":{"path":"."}}',
        f'Proyecto seleccionado: {project or "ninguno; usa project.select si necesitas una carpeta"}',
        'Herramientas disponibles:',
    ]
    for name in tools:
        spec = system_tools.TOOL_SPECS.get(name)
        if spec:
            lines.append(f'- {name}({_args_text(spec)}): {spec["desc"]}')
    return '\n'.join(lines)


def user_prompt(task, project, steps, context=''):
    lines = [f'Petición: {task}', f'Proyecto: {project or "ninguno"}']
    if context:
        lines.append('Contexto reciente:')
        lines.append(context[:2000])
    lines.append('Pasos anteriores:')
    if not steps:
        lines.append('(ninguno)')
    else:
        for index, step in enumerate(steps, 1):
            lines.append(f'{index}. {step["tool"]}')
            lines.append(f'   resultado: {step["result"][:MAX_RESULT]}')
    lines.append('Decide el siguiente paso. Responde solo con JSON.')
    lines.append('Si el resultado anterior ya responde a la petición, usa {"final":"respuesta"} y no repitas la herramienta.')
    return '\n'.join(lines)


def run(task, plan, execute, confirm, select_project, cancel=None,
        on_tool=None, max_steps=MAX_STEPS, project=None, allow_task=True,
        context=''):
    """Run a bounded plan/execute loop; callbacks keep it independent from GTK."""
    tools = system_tools.tools_for(task)

    def stopped():
        return bool(cancel and cancel.is_set())

    steps = []
    used_tool = False
    attempted = False
    forced = False
    signatures = set()
    last_result = None
    for _ in range(max_steps):
        if stopped():
            return ('cancelled', 'Agente cancelado.')
        system = system_prompt(project, tools)
        prompt = user_prompt(task, project, steps, context)
        raw = plan(system, prompt)
        action = parse_action(raw)
        if action is None:
            repaired = prompt + '\nTu respuesta anterior no era JSON válido. Responde SOLO con JSON.'
            raw = plan(system, repaired)
            action = parse_action(raw)
        if action is None:
            return ('error', 'El modelo no devolvió una acción JSON válida: ' + str(raw)[:500])
        if 'final' in action:
            if not used_tool and not attempted and not forced and system_tools.needs_tool_first(task):
                forced = True
                steps.append({'tool': '(sistema)',
                              'result': 'No has usado ninguna herramienta. Llama primero a una herramienta adecuada.'})
                continue
            if forced and not used_tool and not attempted:
                return ('error', 'El modelo no usó ninguna herramienta para una tarea que la requiere.')
            if last_result is not None and last_result.ok and _bad_final(action['final'], steps, last_result):
                return ('answer', f'{last_result.title}\n{last_result.text}')
            return ('answer', action['final'])
        name = action['tool']
        args = action['args']
        attempted = True
        if name == 'project.select':
            project = select_project()
            steps.append({'tool': name, 'result': f'Proyecto: {project}' if project else 'Cancelado'})
            continue
        if name not in tools:
            steps.append({'tool': name, 'result': f'Herramienta no disponible: {name}'})
            continue
        if name == 'task':
            if not allow_task:
                steps.append({'tool': name, 'result': 'task no está disponible dentro de una subtarea.'})
                continue
            subtask = args.get('prompt') or args.get('description') or ''
            if not subtask:
                steps.append({'tool': name, 'result': 'Falta la instrucción de la subtarea.'})
                continue
            outcome = run(subtask, plan, execute, confirm, select_project, cancel,
                          on_tool=on_tool, max_steps=2, project=project, allow_task=False)
            if outcome[0] == 'cancelled':
                return outcome
            result = system_tools.ToolResult('task', 'Subtarea', outcome[1],
                                             outcome[0] == 'answer')
            used_tool = True
            last_result = result
            steps.append({'tool': name,
                          'result': f'{outcome[0]}: {outcome[1][:MAX_RESULT]}'})
            return outcome
        spec = system_tools.TOOL_SPECS.get(name)
        if spec is None:
            steps.append({'tool': name, 'result': f'Herramienta desconocida: {name}'})
            continue
        if spec.get('needs_project') and not project:
            project = select_project()
            if not project:
                steps.append({'tool': name, 'result': 'No se seleccionó ningún proyecto.'})
                continue
        if stopped():
            return ('cancelled', 'Agente cancelado.')
        signature = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
        if signature in signatures:
            steps.append({'tool': name,
                          'result': 'Ya ejecutaste esta herramienta con los mismos argumentos; usa el resultado anterior.'})
            continue
        signatures.add(signature)
        if spec.get('confirm'):
            detail = system_tools.preview(name, args, project)
            if confirm is None or not confirm(name, args, detail):
                steps.append({'tool': name, 'result': 'El usuario canceló la acción.'})
                continue
        result = execute(name, args, project)
        used_tool = True
        last_result = result
        if on_tool:
            on_tool(name, result)
        steps.append({'tool': name, 'result': result.text[:MAX_RESULT]})
        if result.ok and name in DIRECT_TOOLS and _simple_task(task):
            return ('answer', f'{result.title}\n{result.text}')
    if last_result is not None:
        return ('answer' if last_result.ok else 'error',
                f'{last_result.title}\n{last_result.text}')
    return ('error', 'He alcanzado el límite de pasos sin una respuesta final.')
