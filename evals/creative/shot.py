#!/usr/bin/env python3
"""shot.py DIR OUT_PREFIX: serve DIR/index.html with an injected input driver, screenshot title screen and gameplay."""
import http.server, os, subprocess, sys, threading, time, socketserver
DIR, OUT = os.path.abspath(sys.argv[1]), sys.argv[2]
PROF = os.environ.get('FF_PROFILE', os.path.join(os.path.dirname(os.path.abspath(__file__)), '.ffprof'))
INJ = r"""<script>
(function(){
 var errs=[];
 function show(){var d=document.getElementById('__err');if(!d){d=document.createElement('div');d.id='__err';d.style.cssText='position:fixed;left:0;bottom:0;right:0;z-index:99999;background:#b00;color:#fff;font:14px monospace;padding:6px;white-space:pre-wrap';(document.body||document.documentElement).appendChild(d);}d.textContent='JS ERROR: '+errs.join('\n');}
 window.addEventListener('error',function(e){errs.push(e.message+' @'+e.lineno);if(document.body)show();});
 window.addEventListener('DOMContentLoaded',function(){if(errs.length)show();});
 if(!/play=1/.test(location.search))return;
 var keys=['Enter',' ','ArrowLeft','ArrowRight','ArrowUp','ArrowDown','a','d','w','s','e','f','1','2'];
 function key(k){var c=k==' '?'Space':(k.length==1?(/\d/.test(k)?'Digit'+k:'Key'+k.toUpperCase()):k);
  [document,window,document.body,document.activeElement].forEach(function(t){if(!t)return;
   t.dispatchEvent(new KeyboardEvent('keydown',{key:k,code:c,bubbles:true}));});
  setTimeout(function(){[document,window,document.body].forEach(function(t){if(t)t.dispatchEvent(new KeyboardEvent('keyup',{key:k,code:c,bubbles:true}));});},120);}
 function click(fx,fy){var el=document.querySelector('canvas')||document.body;var r=el.getBoundingClientRect();var x=r.left+r.width*fx,y=r.top+r.height*fy;
  var t=document.elementFromPoint(x,y)||el;['mousemove','pointermove','mousedown','pointerdown','mouseup','pointerup','click'].forEach(function(n){
  var E=n.indexOf('pointer')==0?PointerEvent:MouseEvent;t.dispatchEvent(new E(n,{clientX:x,clientY:y,bubbles:true,button:0,buttons:n.indexOf('down')>0?1:0}));});}
 function startBtn(){var b=[].slice.call(document.querySelectorAll('button,[id*=start],[class*=start]')).filter(function(b){return b.offsetParent!==null;});if(b[0])b[0].click();}
 var t=300;
 setTimeout(function(){startBtn();click(.5,.5);key('Enter');key(' ');},t);
 for(var i=0;i<40;i++){(function(i){setTimeout(function(){key(keys[2+(i%12)]);if(i%3==0)click(.2+.6*Math.random(),.3+.5*Math.random());},t+400+i*130);})(i);}
})();
</script>"""
class H(http.server.SimpleHTTPRequestHandler):
    def __init__(s, *a, **k): super().__init__(*a, directory=DIR, **k)
    def log_message(s, *a): pass
    def do_GET(s):
        if s.path.startswith('/slow'):
            time.sleep(6.5); s.send_response(200); s.send_header('Content-Type', 'image/gif'); s.end_headers()
            s.wfile.write(b'GIF89a\x01\x00\x01\x00\x00\x00\x00;'); return
        if s.path.split('?')[0] in ('/', '/index.html'):
            html = open(os.path.join(DIR, 'index.html'), encoding='utf-8', errors='replace').read()
            i = html.lower().find('<head>')
            inj = INJ + ('<img src="/slow" style="display:none">' if ('play=1' in s.path or 'wait=1' in s.path) else '')
            html = html[:i + 6] + inj + html[i + 6:] if i >= 0 else inj + html
            b = html.encode(); s.send_response(200); s.send_header('Content-Type', 'text/html; charset=utf-8')
            s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b); return
        super().do_GET()
class TS(socketserver.ThreadingMixIn, http.server.HTTPServer): daemon_threads = True
srv = TS(('127.0.0.1', 0), H); port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
for q, suf in (('?wait=1', 'title'), ('?play=1', 'play')):
    subprocess.run(['timeout', '90', 'firefox', '--headless', '--no-remote', '--profile', PROF, '--window-size=1280,860',
                    '--screenshot', f'{OUT}_{suf}.png', f'http://127.0.0.1:{port}/{q}'], capture_output=True)
    print(suf, os.path.exists(f'{OUT}_{suf}.png'))
srv.shutdown()
