import subprocess,time,urllib.request,json,sys
for name in sys.argv[1:]:
 with open(name+'-mtplog','w') as out:
  p=subprocess.Popen([name+'/bin/llama-server','-m','small/mtp.gguf','--spec-type','draft-mtp','--spec-draft-n-max','3','-c','256','-np','1','-t','2','--port','19172','--load-mode','mmap','--lazy-mode','on','-ot','per_layer_token_embd=CPU'],stdout=out,stderr=out)
  try:
   for _ in range(120):
    assert p.poll() is None
    try:urllib.request.urlopen('http://127.0.0.1:19172/health',timeout=2).read();break
    except OSError:time.sleep(.1)
   for j in range(2):
    d=json.loads(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:19172/completion',data=json.dumps(dict(prompt=[10,11,12+j,13],n_predict=32,temperature=0,ignore_eos=True,cache_prompt=False)).encode(),headers={'Content-Type':'application/json'}),timeout=20).read())
    print(name,d['timings'])
    assert d['timings']['draft_n']>0 and d['timings']['predicted_n']==32
  finally:
   p.terminate()
   try:p.wait(3)
   except subprocess.TimeoutExpired:p.kill();p.wait()
