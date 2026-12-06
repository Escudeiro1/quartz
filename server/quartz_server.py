#!/usr/bin/env python3
"""OpenAI-compatible HTTP server in front of the Quartz engine (engine/server.h), Qwen4-35B-A3B.
Adapted from the qwen38 engine's server.

The engine runs as a child process (`quartz --serve`) and speaks JSON lines over stdin/stdout. This side:
  - renders the chat template stored in the GGUF (jinja2; request chat_template_kwargs such as
    enable_thinking / reasoning_effort pass through), so earlier turns come back as the same tokens and
    the engine can reuse its cache
  - splits the reply into reasoning_content / content / tool_calls (Qwen's XML tool-call format),
    as llama.cpp's server does
  - streams Server-Sent Events, one request at a time (the engine has one model and one cache)
  - a chat page at / (server/webui/index.html: streaming, reasoning, markdown, images, chats kept in the browser)
  - images (OpenAI image_url parts: data: URLs or http(s)): decoded and resized as llama.cpp's mtmd does
    for Qwen3-VL (aspect kept, sides multiples of 32, 8..4096 tokens, bicubic, black padding), written
    as raw RGB for the engine, which runs the vision encoder (--mmproj)

  python3 server/quartz_server.py [--gguf SHARD1.gguf] [--mmproj mmproj-BF16.gguf] [--port 8092] [-- extra engine args]
  (or set QUARTZ_MODEL / QUARTZ_MMPROJ)
"""
import argparse, base64, io, json, math, os, random, re, string, subprocess, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_MODEL = 'Qwen4-35B-A3B-UD-IQ4_XS'
DEFAULT_MMPROJ = os.environ.get('QUARTZ_MMPROJ', '')  # vision encoder; '' = text only
EFFORT_ALIASES = {'none': 'off', 'minimal': 'low', 'medium': 'high', 'max': 'xhigh', 'maximum': 'xhigh'}
TEMPLATE_KWARGS = {}  # the template's defaults (reasoning effort high, preserve_thinking)


class Engine:
    def __init__(self, cmd, log):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0)
        self.lock = threading.Lock()
        while True:  # warm-up logs go to stderr; the first stdout line says ready
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError('engine exited during start-up (see the log)')
            msg = json.loads(line)
            if msg.get('ready'):
                self.info = msg
                break

    def send(self, obj):
        self.p.stdin.write((json.dumps(obj) + '\n').encode())
        self.p.stdin.flush()

    def lines(self):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError('engine exited')
            yield json.loads(line)


class GenerationTag(jinja2.ext.Extension):
    """HF's {% generation %} ... {% endgeneration %} (assistant-mask markers): renders its body as is"""
    tags = {'generation'}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(('name:endgeneration',), drop_needle=True)


def make_template(src):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols', GenerationTag])
    env.filters['tojson'] = lambda x, indent=None, ensure_ascii=False, separators=None, sort_keys=False: \
        json.dumps(x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)
    env.globals['raise_exception'] = raise_exception
    return env.from_string(src)


class BadRequest(Exception):
    pass


IMAGE_PARTS = ('image_url', 'image', 'input_image')


def load_image(part):
    """an OpenAI content part -> PIL RGB image (data: URL, http(s) URL or raw base64)"""
    from PIL import Image
    v = part.get('image_url', part.get('image', part.get('url')))
    url = v.get('url') if isinstance(v, dict) else v
    if not isinstance(url, str) or not url:
        raise BadRequest('image part without a URL')
    try:
        if url.startswith('data:'):
            data = base64.b64decode(url.split(',', 1)[1])
        elif url.startswith(('http://', 'https://')):
            with urllib.request.urlopen(url, timeout=30) as r:
                data = r.read()
        else:
            data = base64.b64decode(url)
        img = Image.open(io.BytesIO(data))
        img.load()
    except BadRequest:
        raise
    except Exception as e:
        raise BadRequest(f'cannot read image: {e}')
    return img.convert('RGB')  # like stb_image with 3 channels: alpha dropped, EXIF orientation ignored


def image_target(w, h, max_tokens):
    """llama.cpp mtmd (Qwen3-VL): calc_size_preserved_ratio with align 32, 8..max_tokens tokens of 32x32"""
    import numpy as np
    f32 = np.float32
    align, min_px, max_px = 32, 8 * 1024, max_tokens * 1024
    rnd = lambda x: int(math.floor(float(f32(x) / f32(align)) + 0.5)) * align  # std::round, half away from zero
    w_bar, h_bar = max(align, rnd(w)), max(align, rnd(h))
    if w_bar * h_bar > max_px:
        beta = float(np.sqrt(f32(h) * f32(w) / f32(max_px)))
        h_bar = max(align, int(math.floor(float(f32(h) / f32(beta) / f32(align)))) * align)
        w_bar = max(align, int(math.floor(float(f32(w) / f32(beta) / f32(align)))) * align)
    elif w_bar * h_bar < min_px:
        beta = float(np.sqrt(f32(min_px) / (f32(h) * f32(w))))
        h_bar = int(math.ceil(float(f32(h) * f32(beta) / f32(align)))) * align
        w_bar = int(math.ceil(float(f32(w) * f32(beta) / f32(align)))) * align
    return w_bar, h_bar


def preprocess_image(img, max_tokens):
    """resize into the target with the aspect ratio kept (bicubic, size rounded up), centred on black"""
    from PIL import Image
    import numpy as np
    w, h = img.size
    tw, th = image_target(w, h, max_tokens)
    if (tw, th) == (w, h):
        return img
    scale = min(np.float32(tw) / np.float32(w), np.float32(th) / np.float32(h))
    nw = min(int(math.ceil(float(np.float32(w) * scale))), tw)
    nh = min(int(math.ceil(float(np.float32(h) * scale))), th)
    out = Image.new('RGB', (tw, th), (0, 0, 0))
    out.paste(img.resize((nw, nh), Image.BICUBIC), ((tw - nw) // 2, (th - nh) // 2))
    return out


SPECIAL_RX = None  # regex of the engine's special-token strings (set at start-up from the engine)
ESC = '\ue000'      # the engine encodes a special-token string right after U+E000 as ordinary text


def escape_specials(v):
    """Special-token strings inside message text ('<|im_start|>' in a file the model read, say) must reach the
    model as the text they are, not as control tokens that fake a turn boundary. Works through strings,
    lists and dicts (tool-call arguments)."""
    if SPECIAL_RX is None:
        return v
    if isinstance(v, str):
        return SPECIAL_RX.sub(lambda m: ESC + m.group(0), v) if '<' in v else v
    if isinstance(v, list):
        return [escape_specials(x) for x in v]
    if isinstance(v, dict):
        return {k: escape_specials(x) for k, x in v.items()}
    return v


def prepare_messages(messages, marker=None):
    """OpenAI messages -> what the template expects (as llama.cpp does): tool-call arguments as objects,
    content parts as text. A message with images becomes one string, as in llama.cpp's server: each image
    is replaced by `marker`, text parts are joined with newlines except next to a marker. Returns the
    messages and the images (PIL) in prompt order."""
    out, images = [], []
    for m in messages:
        m = dict(m)
        for k in ('content', 'reasoning_content'):
            if isinstance(m.get(k), str):
                m[k] = escape_specials(m[k])
            elif isinstance(m.get(k), list):
                m[k] = [dict(it, text=escape_specials(it['text'])) if isinstance(it, dict) and isinstance(it.get('text'), str) else it
                        for it in m[k]]
        c = m.get('content')
        if isinstance(c, list):
            if any(it.get('type') in IMAGE_PARTS for it in c):
                if marker is None:
                    raise BadRequest('image input is not enabled (start the server with an mmproj)')
                text, last_marker = '', False
                for it in c:
                    t = it.get('type')
                    if t in IMAGE_PARTS:
                        images.append(load_image(it))
                        text += marker; last_marker = True
                    elif t == 'text' or 'text' in it:
                        if not last_marker and text:
                            text += '\n'
                        text += it.get('text', ''); last_marker = False
                    elif t in ('video', 'input_audio'):
                        raise BadRequest(f'{t} input is not supported by the Quartz engine')
                m['content'] = text
            else:
                parts = []
                for it in c:
                    if it.get('type') in ('video', 'input_audio'):
                        raise BadRequest(f'{it.get("type")} input is not supported by the Quartz engine')
                    parts.append({'type': 'text', 'text': it.get('text', '')})
                m['content'] = parts
        if m.get('tool_calls'):
            calls = []
            for tc in m['tool_calls']:
                tc = json.loads(json.dumps(tc))
                fn = tc.get('function', tc)
                args = fn.get('arguments')
                if isinstance(args, str):
                    try:
                        fn['arguments'] = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        fn['arguments'] = {'raw': args}
                fn['arguments'] = escape_specials(fn['arguments'])
                calls.append(tc)
            m['tool_calls'] = calls
        out.append(m)
    return out, images


def param_types(tools):
    """tool name -> {parameter: JSON-schema type}, to turn XML parameter text back into JSON values."""
    types = {}
    for t in tools or []:
        fn = t.get('function', t)
        props = (fn.get('parameters') or {}).get('properties') or {}
        types[fn.get('name')] = {k: (v or {}).get('type') for k, v in props.items()}
    return types


def parse_tool_calls(text, types):
    """'<tool_call>\\n<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>\\n</function>\\n</tool_call>' blocks."""
    calls = []
    pos = 0
    while True:
        a = text.find('<tool_call>', pos)
        if a < 0:
            break
        b = text.find('</tool_call>', a)
        block = text[a + len('<tool_call>'): b if b >= 0 else len(text)]
        pos = b + len('</tool_call>') if b >= 0 else len(text)
        f = block.find('<function=')
        if f < 0:
            continue
        name = block[f + len('<function='): block.find('>', f)].strip()
        args = {}
        q = 0
        while True:
            pa = block.find('<parameter=', q)
            if pa < 0:
                break
            pe = block.find('>', pa)
            pname = block[pa + len('<parameter='): pe].strip()
            pb = block.find('</parameter>', pe)
            raw = block[pe + 1: pb if pb >= 0 else len(block)]
            q = pb + len('</parameter>') if pb >= 0 else len(block)
            if raw.startswith('\n'):
                raw = raw[1:]
            if raw.endswith('\n'):
                raw = raw[:-1]
            ptype = types.get(name, {}).get(pname)
            if ptype == 'string':
                args[pname] = raw
            else:
                try:
                    args[pname] = json.loads(raw)
                except json.JSONDecodeError:
                    args[pname] = raw
        calls.append({'id': 'call_' + ''.join(random.choices(string.ascii_letters + string.digits, k=24)),
                      'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args, ensure_ascii=False)}})
    return calls


class ReplySplitter:
    """Incrementally splits generated text into reasoning / content / tool-call text. Holds back what
    could still turn into a tag (or trailing whitespace before one), so nothing has to be taken back."""
    def __init__(self, thinking, stops=()):
        self.stops = [x for x in stops if x]  # OpenAI `stop`: end the reply at the first one (in content)
        self.stopped = False
        self.state = 'think' if thinking else 'content'
        self.buf = ''
        self.lead = True  # strip whitespace at the start of each part
        self.reasoning, self.content, self.tool_text = '', '', ''

    @staticmethod
    def _hold(s, tag):  # chars to hold back: a suffix that starts the tag, plus the whitespace before it
        k = next((j for j in range(min(len(tag) - 1, len(s)), 0, -1) if s.endswith(tag[:j])), 0)
        rest = s[:len(s) - k]
        return k + len(rest) - len(rest.rstrip())

    def feed(self, text, final=False):
        """returns a list of (kind, text) deltas, kind in reasoning/content"""
        self.buf += text
        out = []
        while True:
            if self.state == 'think':
                i = self.buf.find('</think>')
                if i >= 0:
                    self._emit(out, 'reasoning', self.buf[:i].rstrip())
                    self.buf = self.buf[i + len('</think>'):]
                    self.state, self.lead = 'content', True
                    continue
                keep = 0 if final else self._hold(self.buf, '</think>')
                self._emit(out, 'reasoning', self.buf[:len(self.buf) - keep] if not final else self.buf.rstrip())
                self.buf = self.buf[len(self.buf) - keep:] if keep else ''
                return out
            if self.state == 'content':
                hits = [j for j in (self.buf.find(x) for x in self.stops) if j >= 0]
                if hits and (self.buf.find('<tool_call>') < 0 or min(hits) < self.buf.find('<tool_call>')):
                    self._emit(out, 'content', self.buf[:min(hits)])
                    self.buf, self.state, self.stopped = '', 'stopped', True
                    return out
                i = self.buf.find('<tool_call>')
                if i >= 0:
                    self._emit(out, 'content', self.buf[:i].rstrip())
                    self.tool_text += self.buf[i:]
                    self.buf, self.state = '', 'tools'
                    return out
                keep = 0 if final else max([self._hold(self.buf, '<tool_call>')] + [self._hold(self.buf, x) for x in self.stops])
                self._emit(out, 'content', self.buf[:len(self.buf) - keep] if not final else self.buf.rstrip())
                self.buf = self.buf[len(self.buf) - keep:] if keep else ''
                return out
            if self.state == 'tools':
                self.tool_text += self.buf
            self.buf = ''  # 'stopped': the rest is dropped
            return out

    def _emit(self, out, kind, s):
        if self.lead:
            s = s.lstrip()
            if not s:
                return
            self.lead = False
        if not s:
            return
        if kind == 'reasoning':
            self.reasoning += s
        else:
            self.content += s
        out.append((kind, s))


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    server_version = 'quartz'

    def log_message(self, fmt, *args):
        sys.stderr.write('[http] ' + (fmt % args) + '\n')

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ('/', '/index.html'):  # the chat page (server/webui/index.html)
            try:
                page = open(os.path.join(HERE, 'webui', 'index.html'), 'rb').read()
            except OSError:
                return self._json(404, {'error': {'message': 'web UI not installed'}})
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(page)))
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.wfile.write(page)
            return
        if self.path in ('/health', '/v1/health'):
            return self._json(200, {'status': 'ok'})
        if self.path in ('/v1/models', '/models'):
            return self._json(200, {'object': 'list', 'data': [{'id': APP.model_id, 'object': 'model', 'owned_by': 'quartz',
                                                                 'meta': {'n_ctx': APP.engine.info['n_ctx']},
                                                                 'capabilities': ['completion'] + (['multimodal'] if APP.vision else [])}]})
        if self.path == '/status':  # cache state, for tests
            with APP.engine.lock:
                APP.engine.send({'cmd': 'status'})
                return self._json(200, next(APP.engine.lines()))
        self._json(404, {'error': {'message': 'not found'}})

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        try:
            req = json.loads(self.rfile.read(n) or b'{}')
        except json.JSONDecodeError:
            return self._json(400, {'error': {'message': 'invalid JSON'}})
        if self.path not in ('/v1/chat/completions', '/chat/completions'):
            return self._json(404, {'error': {'message': 'not found'}})
        try:
            self.chat(req)
        except BadRequest as e:
            self._json(400, {'error': {'message': str(e), 'type': 'invalid_request_error'}})

    def chat(self, req):
        tools = req.get('tools') or None
        if req.get('tool_choice') == 'none':
            tools = None
        kwargs = dict(TEMPLATE_KWARGS)
        kwargs.update(req.get('chat_template_kwargs') or {})
        if req.get('reasoning_effort'):
            kwargs['reasoning_effort'] = req['reasoning_effort']
        if kwargs.get('reasoning_effort') is not None:  # Qwen4 knows xhigh/high/low/off: map the OpenAI names onto them
            kwargs['reasoning_effort'] = EFFORT_ALIASES.get(str(kwargs['reasoning_effort']).lower(), kwargs['reasoning_effort'])
        marker = ('<__media_' + ''.join(random.choices(string.ascii_letters + string.digits, k=16)) + '__>') if APP.vision else None
        messages, images = prepare_messages(req.get('messages') or [], marker)
        try:
            prompt = APP.template.render(messages=messages, tools=tools,
                                         add_generation_prompt=True, bos_token='', eos_token='<|im_end|>', **kwargs)
        except jinja2.exceptions.TemplateError as e:
            raise BadRequest(f'chat template: {e}')
        if images and prompt.count(marker) != len(images):
            raise BadRequest('images in this position are not supported by the chat template')
        thinking = prompt.endswith('<think>')  # Qwen4: '<think>' opens reasoning, '<think></think>' skips it
        rid = 'chatcmpl-' + ''.join(random.choices(string.ascii_letters + string.digits, k=24))
        ereq = {'id': rid, 'prompt': prompt,
                'max_tokens': req.get('max_completion_tokens') or req.get('max_tokens') or APP.max_tokens}
        for k in ('temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty', 'seed'):
            if req.get(k) is not None:
                ereq[k] = req[k]
        files = []
        if images:
            ereq['image_marker'] = marker
            ereq['images'] = []
            for i, img in enumerate(images):
                img = preprocess_image(img, APP.image_max_tokens)
                f = os.path.join(APP.tmp, f'{rid}_{i}.rgb')
                with open(f, 'wb') as fp:
                    fp.write(img.tobytes())
                files.append(f)
                ereq['images'].append({'file': f, 'w': img.size[0], 'h': img.size[1]})
        try:
            self.run_request(req, ereq, rid, tools, thinking, types_=param_types(tools))
        finally:
            for f in files:
                try:
                    os.remove(f)
                except OSError:
                    pass

    def run_request(self, req, ereq, rid, tools, thinking, types_):
        sys.stderr.write('[request] ' + json.dumps({k: req.get(k) for k in ('temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty', 'max_tokens', 'max_completion_tokens', 'stream', 'reasoning_effort')}) +
                         f' messages={len(req.get("messages") or [])} tools={len(tools or [])} images={len(ereq.get("images", []))}\n')
        stream = bool(req.get('stream'))
        include_usage = bool((req.get('stream_options') or {}).get('include_usage'))
        created = int(time.time())
        stops = req.get('stop') or []
        split = ReplySplitter(thinking, [stops] if isinstance(stops, str) else list(stops)[:4])
        types = types_

        def chunk(delta, finish=None, extra=None):
            c = {'id': rid, 'object': 'chat.completion.chunk', 'created': created, 'model': APP.model_id,
                 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
            if extra:
                c.update(extra)
            return c

        alive = True

        def sse(obj):
            nonlocal alive
            if not alive:
                return
            data = b'data: ' + (obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()) + b'\n\n'
            try:
                self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n')
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                alive = False

        with APP.engine.lock:  # one request at a time; others wait here
            if stream:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                sse(chunk({'role': 'assistant', 'content': None}))
            APP.engine.send(ereq)
            done = None
            cancelled = False
            for msg in APP.engine.lines():
                if msg.get('id') != rid:
                    continue
                if 'text' in msg:
                    for kind, s in split.feed(msg['text']):
                        if stream:
                            sse(chunk({'reasoning_content' if kind == 'reasoning' else 'content': s}))
                    if ((stream and not alive) or split.stopped) and not cancelled:
                        APP.engine.send({'cmd': 'cancel'})  # the client went away, or a stop sequence came
                        cancelled = True
                if msg.get('done'):
                    done = msg
                    break
            for kind, s in split.feed('', final=True):
                if stream:
                    sse(chunk({'reasoning_content' if kind == 'reasoning' else 'content': s}))
        if done.get('finish') == 'error' and not stream:
            return self._json(400, {'error': {'message': done.get('error', 'engine error')}})
        calls = parse_tool_calls(split.tool_text, types) if split.tool_text else []
        finish = 'tool_calls' if calls else ('length' if done.get('finish') == 'length' else 'stop')
        if os.environ.get('QS_DUMP'):  # debug: keep each request, its templated prompt and the raw reply
            with open(os.path.join(os.environ['QS_DUMP'], f'{time.strftime("%H%M%S")}_{rid}.json'), 'w') as f:
                json.dump({'request': req, 'prompt_tail': ereq.get('prompt', '')[-6000:], 'reasoning': split.reasoning,
                           'content': split.content, 'tool_text': split.tool_text, 'calls': calls, 'finish': finish,
                           'done': done}, f, ensure_ascii=False, indent=1)
        usage = {'prompt_tokens': done.get('prompt_tokens', 0), 'completion_tokens': done.get('completion_tokens', 0),
                 'total_tokens': done.get('prompt_tokens', 0) + done.get('completion_tokens', 0),
                 'prompt_tokens_details': {'cached_tokens': done.get('cached_tokens', 0)}}
        timings = {'cache_n': done.get('cached_tokens', 0), 'prompt_n': done.get('prompt_tokens', 0) - done.get('cached_tokens', 0),
                   'prompt_ms': done.get('prompt_ms', 0), 'predicted_n': done.get('completion_tokens', 0),
                   'predicted_ms': done.get('predicted_ms', 0), 'seq': done.get('seq'), 'resume': done.get('resume')}
        # llama.cpp-compatible rates (clients and benchmark scripts read these)
        timings['prompt_per_second'] = timings['prompt_n'] * 1000.0 / timings['prompt_ms'] if timings['prompt_ms'] else 0.0
        timings['predicted_per_second'] = timings['predicted_n'] * 1000.0 / timings['predicted_ms'] if timings['predicted_ms'] else 0.0
        if stream:
            for i, c in enumerate(calls):
                sse(chunk({'tool_calls': [{'index': i, **c}]}))
            sse(chunk({}, finish, {'timings': timings}))
            if include_usage:
                u = chunk({}, None, {'usage': usage}); u['choices'] = []
                sse(u)
            sse(b'[DONE]')
            if alive:
                try:
                    self.wfile.write(b'0\r\n\r\n'); self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
            return
        msg = {'role': 'assistant', 'content': split.content if (split.content or not calls) else None}
        if split.reasoning:
            msg['reasoning_content'] = split.reasoning
        if calls:
            msg['tool_calls'] = calls
        self._json(200, {'id': rid, 'object': 'chat.completion', 'created': created, 'model': APP.model_id,
                         'choices': [{'index': 0, 'message': msg, 'finish_reason': finish}], 'usage': usage, 'timings': timings})


class App:
    pass


APP = App()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8092)
    ap.add_argument('--model', default=DEFAULT_MODEL, help='model name reported by the API')
    ap.add_argument('--gguf', default=os.environ.get('QUARTZ_MODEL', ''), help="shard 1 of the UD-IQ4_XS GGUF ('' = the engine's default)")
    ap.add_argument('--mmproj', default=DEFAULT_MMPROJ, help="vision encoder ('' = no image input)")
    ap.add_argument('--engine', default=os.path.join(ROOT, 'build', 'quartz'))
    ap.add_argument('--mtp', type=int, default=3, help='MTP drafts per step (0 = off)')
    ap.add_argument('--ctx', type=int, default=524288)
    ap.add_argument('--kv-vram', action='store_true', help='keep the context in VRAM (fast up to ~64k fp16 / 128k int8) instead of RAM')
    ap.add_argument('--kv16', action='store_true', help='store K/V in fp16 instead of int8')
    ap.add_argument('--max-tokens', type=int, default=20000, help='reply limit when the request sets none')
    ap.add_argument('--log', default=os.path.join(ROOT, 'server', 'engine.log'))
    ap.add_argument('engine_args', nargs='*', help='extra engine arguments (after --)')
    a = ap.parse_args()
    cmd = [a.engine, '--serve', '--mtp', str(a.mtp), '--ctx', str(a.ctx)] + (['-m', a.gguf] if a.gguf else []) + (['--mmproj', a.mmproj] if a.mmproj else []) \
        + ([] if a.kv_vram else ['--kv-ram']) + ([] if a.kv16 else ['--kv8']) + a.engine_args
    log = open(a.log, 'a', buffering=1)
    log.write(f'\n==== {time.ctime()}: {" ".join(cmd)}\n')
    t0 = time.time()
    APP.engine = Engine(cmd, log)
    APP.template = make_template(APP.engine.info['chat_template'])
    global SPECIAL_RX
    if APP.engine.info.get('specials'):
        SPECIAL_RX = re.compile('|'.join(re.escape(x) for x in sorted(APP.engine.info['specials'], key=len, reverse=True)))
    APP.model_id = a.model
    APP.max_tokens = a.max_tokens
    APP.vision = bool(APP.engine.info.get('vision'))
    APP.image_max_tokens = APP.engine.info.get('image_max_tokens', 0)
    APP.tmp = os.path.join(HERE, 'tmp')
    os.makedirs(APP.tmp, exist_ok=True)
    print(f'quartz ready in {time.time() - t0:.0f} s: http://{a.host}:{a.port}/v1 (context {APP.engine.info["n_ctx"]}'
          f'{", images" if APP.vision else ""})', flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        APP.engine.p.terminate()


if __name__ == '__main__':
    main()
