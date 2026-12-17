#!/usr/bin/env python3
"""Parallel Millet thinking bridge for VS Code. Run as the rootless Podman user on Chimera.
Start a 32K mode first. No changes to the model, launcher or Odysseus data.
"""
import tempfile, argparse, http.client, json, os, re, secrets, subprocess as sp, sys, time
from pathlib import Path

NAME='millet4-thinking'
NET='millet4-private'
LINK='naero-lab'
LABEL='local.millet.thinking'
KEY=Path.home()/'.local/share/millet-q4/vscode.key'
URL='http://127.0.0.1:17013/v1/chat/completions'
REMOTE='http://millet4-thinking:17013/v1/chat/completions'
# This code runs inside an isolated, read-only Python container. Its only
# upstream is llama.cpp. No project bind mount or Podman socket is required.
SERVER=r"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client, json, secrets, socket
from pathlib import Path
key=Path('/run/millet.key').read_text().strip()
if len(key)<40: raise RuntimeError('Missing Millet key')
class Gateway(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_GET(self): self.route()
    def do_POST(self): self.route()
    def route(self):
        if self.headers.get('Origin') or not secrets.compare_digest(
                self.headers.get('Authorization','').encode(),('Bearer '+key).encode()):
            self.send_error(401)
            return
        if (self.command,self.path) not in [('GET','/v1/models'),('POST','/v1/chat/completions')]:
            self.send_error(404)
            return
        self.connection.settimeout(60)
        body=None
        if self.command=='POST':
            try:
                n=int(self.headers.get('Content-Length','0'))
                if self.headers.get('Transfer-Encoding') or not 0<n<=8388608:
                    self.send_error(413)
                    return
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict) or data.get('model')!='Millet' or not isinstance(data.get('messages'),list):
                    raise ValueError
                data.pop('reasoning_effort',None)
                data.pop('reasoning_budget',None)
                data['chat_template_kwargs']={'enable_thinking':True,'reasoning_effort':'high'}
                if 'max_completion_tokens' in data:
                    data['max_tokens']=data.pop('max_completion_tokens')
                data['max_tokens']=min(4096,max(1,int(data.get('max_tokens') or 4096)))
                body=json.dumps(data,ensure_ascii=False).encode()
            except (TypeError,ValueError,OverflowError):
                self.send_error(400)
                return
        upstream=http.client.HTTPConnection('millet4-llama',8080,timeout=360)
        sent=False
        try:
            upstream.request(self.command,self.path,body,{'Content-Type':'application/json'})
            res=upstream.getresponse()
            self.send_response(res.status)
            self.send_header('Content-Type',res.getheader('Content-Type','application/json'))
            self.send_header('Cache-Control','no-store')
            self.send_header('Connection','close')
            self.end_headers()
            sent=True
            while True:
                chunk=res.read1(65536)
                if not chunk: break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError,http.client.HTTPException):
            if not sent: self.send_error(502,'Millet unavailable')
        finally:
            upstream.close()
ThreadingHTTPServer(('0.0.0.0',17013),Gateway).serve_forever()
"""

def check(value,msg):
    if not value: raise SystemExit(msg)

def pod(*args):
    return sp.check_output(['podman',*args],text=True).strip()

def exists(kind,name):
    rc=sp.run(['podman',kind,'exists',name]).returncode
    check(rc in (0,1),'Podman lookup failed.')
    return rc==0

def inspect(name):
    return json.loads(pod('container','inspect',name))[0]

def owned():
    if not exists('container',NAME): return False
    check((inspect(NAME)['Config'].get('Labels') or {}).get(LABEL)=='v1','Bridge name already used.')
    return True

def key():
    check(KEY.is_file() and not KEY.is_symlink() and KEY.stat().st_uid==os.getuid()
          and KEY.stat().st_mode & 0o077==0,'Missing or unsafe existing vscode.key.')
    value=KEY.read_text().strip()
    check(re.fullmatch('[A-Za-z0-9_-]{48}',value),'Invalid key file.')
    return value

def request(data=None,auth=True):
    conn=http.client.HTTPConnection('127.0.0.1',17013,timeout=360)
    headers={'Content-Type':'application/json'}
    if auth: headers['Authorization']='Bearer '+key()
    try:
        if data is None: conn.request('GET','/v1/models',headers=headers)
        else: conn.request('POST','/v1/chat/completions',json.dumps(data),headers)
        response=conn.getresponse()
        return response.status,response.read()
    finally: conn.close()

def probe(payload):
    status,raw=request(payload)
    check(status==200,'Probe failed (HTTP %d). Check the server log locally.'%status)
    saw=False
    finished=False
    content=''
    name=args=''
    for line in raw.splitlines():
        if not line.startswith(b'data:'): continue
        data=line[5:].strip()
        if data==b'[DONE]':
            finished=True
            break
        for choice in json.loads(data).get('choices',[]):
            d=choice.get('delta',{})
            if d.get('reasoning_content') or d.get('reasoning'): saw=True
            content+=d.get('content') or ''
            for call in d.get('tool_calls',[]):
                f=call.get('function',{})
                name+=f.get('name') or ''
                args+=f.get('arguments') or ''
            check(choice.get('finish_reason')!='length','Output reached the 4096 token cap. Test inconclusive.')
    check(finished,'Incomplete stream.')
    check(not any(t in content.lower() for t in ('<think>','</think>','<thinking>','</thinking>')),
          'Unparsed thinking tags in answer. Keep the original endpoint pending parser checks.')
    return saw,content.strip(),name,args

def test():
    check(owned() and inspect(NAME)['State']['Running'],'Run start first.')
    for _ in range(40):
        try:
            check(request(auth=False)[0]==401,'Expected HTTP 401.')
            break
        except OSError: time.sleep(.3)
    else: raise SystemExit('No local bridge response. Check podman logs millet4-thinking.')
    status,raw=request()
    check(status==200 and any(m['id']=='Millet' for m in json.loads(raw)['data']),
          'Millet unavailable. Check your 32K mode and network.')
    print('PASS | authentication and model discovery',flush=True)
    p=dict(model='Millet',stream=True,temperature=0.1,max_tokens=4096)
    def ask(question):
        return probe(dict(p,messages=[{'role':'user','content':question}]))
    saw,answer,_,_=ask('Find the smallest positive integer giving remainders 2, 3, 2 modulo 3, 5, 7 respectively. Verify minimality privately and output only the integer.')
    check(bool(answer),'No final answer received.')
    print('PASS | streamed answer received. Exact arithmetic check:',answer=='23',flush=True)
    p['tools']=[dict(type='function',function=dict(name='lookup_sample',description='Look up one sample',
        parameters={'type':'object','properties':{'id':{'type':'string'}},'required':['id']}))]
    saw2,_,name,args=ask('Call lookup_sample once with id NAERO. Respond only with the tool call.')
    try: valid=name=='lookup_sample' and json.loads(args)=={'id':'NAERO'}
    except ValueError: valid=False
    check(valid,'Tool call unconfirmed. Keep the original VS Code URL for now.')
    print('PASS | streamed tool call parsed. No tools executed.')
    if saw or saw2: print('PASS | separate reasoning data observed. No reasoning text printed.')
    else: print('UNCONFIRMED | high thinking requested but no separate reasoning data observed. Check template support.')
    print('VS Code dev container URL:',REMOTE)

def start():
    existing=inspect('millet4-vscode')
    check((existing['Config'].get('Labels') or {}).get('local.millet.vscode')=='v1','Unexpected original bridge.')
    llm=inspect('millet4-llama')
    cmd=llm['Config']['Cmd']
    check(llm['State']['Running'] and '-c' in cmd and cmd[cmd.index('-c')+1]=='32768','Start Peer Assist or another 32K profile first.')
    nets=existing['NetworkSettings'].get('Networks') or {}
    check(NET in nets and LINK in nets,'Original bridge must be on millet4-private and naero-lab.')
    check(json.loads(pod('network','inspect',LINK))[0].get('dns_enabled'),'naero-lab DNS unavailable.')
    value=key()
    if owned():
        if not inspect(NAME)['State']['Running']: pod('start',NAME)
    else:
        # Separate key mount to preserve the original bridge's private SELinux label.
        path=KEY.with_name('thinking.key')
        with tempfile.NamedTemporaryFile(mode='w',dir=KEY.parent,delete=False) as f:
            f.write(value)
        os.replace(f.name,path)
        pod('run','-d','--pull=never','--name',NAME,'--label',LABEL+'=v1',
            '--network',NET,'--network',LINK,'-p','127.0.0.1:17013:17013',
            '--read-only','--image-volume=ignore','--user','0:0','--cap-drop=all',
            '--security-opt=no-new-privileges','--workdir','/tmp',
            '-v',str(path)+':/run/millet.key:ro,Z','--entrypoint','python',existing['Image'],
            '-I','-B','-u','-c',SERVER)
    test()

def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['start','test','stop','remove'])
    a=parser.parse_args().action
    check(os.getuid()!=0 and pod('info','--format','{{.Host.Security.Rootless}}')=='true','Run on Chimera as your normal Podman user.')
    if a=='start': start()
    elif a=='test': test()
    elif owned():
        if a=='stop': pod('stop',NAME)
        else:
            pod('rm','-f',NAME)
            KEY.with_name('thinking.key').unlink(missing_ok=True)
        print('Use original URL: http://millet4-vscode:17012/v1/chat/completions')

if __name__=='__main__':
    try: main()
    except (OSError,sp.SubprocessError,http.client.HTTPException,ValueError) as e: sys.exit(str(e))
