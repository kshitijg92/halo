"""Repeat the two-arm auxiliary check in one process. This does not score the real-paper benchmark."""
import argparse,contextlib,hashlib,http.client,json,os,shutil,signal,socket,subprocess,sys,tempfile,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import reader,verify
MODELS={
    'base':('nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16','a9904d24bcc1d289a1950fa9d2b978c47cf903b9'),
    'r3':('kshgupta1/assay-lab-methods-nemotron-sft','61b2aa14bce9b6d1dea0f8b92431d492ad8eb27d')}
PROTOCOL='e4786398119405bfaf90777c1812539bd8581f3bd40899053d48b077af2d4901'

def need(ok,msg):
    if not ok:raise RuntimeError(msg)

def local_environment():
    env={k:v for k,v in os.environ.items() if not any(z in k.upper() for z in (
        'TOKEN','SECRET','KEY','CREDENTIAL','PASSWORD','AUTH','PROXY','BEARER','SESSION','AWS_'))}
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_DISABLED='true',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
               HF_DATASETS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='4',VLLM_ENABLE_V1_MULTIPROCESSING='1',PYTHONDONTWRITEBYTECODE='1',
               WANDB_MODE='disabled',NO_PROXY='localhost,127.0.0.1')
    return env

def command(model):
    exe=shutil.which('vllm') or str(Path(sys.executable).with_name('vllm'))
    return [exe,'serve',str(model),'--served-model-name','checked','--host','127.0.0.1',
        '--tensor-parallel-size','2','--trust-remote-code','--mamba-ssm-cache-dtype','float32',
        '--dtype','bfloat16','--max-model-len','32768','--gpu-memory-utilization','0.90',
        '--enable-prefix-caching','--seed','1','--port','8000']

def ready():
    cl=http.client.HTTPConnection('127.0.0.1',8000,timeout=5)
    try:
        cl.request('GET','/v1/models')
        answer=cl.getresponse()
        return answer.status==200 and any(m['id']=='checked' for m in json.load(answer)['data'])
    except (OSError,ValueError,http.client.HTTPException):return False
    finally:cl.close()

@contextlib.contextmanager
def server(root,model):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        s.bind(('127.0.0.1',8000))
    svc=subprocess.Popen(command(model),env=local_environment(),cwd=root,stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL,start_new_session=True)
    try:
        end=time.monotonic()+900
        while time.monotonic()<end:
            need(svc.poll() is None,'server exited during startup')
            if ready():break
            time.sleep(4)
        else:raise TimeoutError('vLLM startup')
        yield
        need(svc.poll() is None,'server exited during scoring')
    finally:
        if svc.poll() is None:
            with contextlib.suppress(ProcessLookupError):os.killpg(svc.pid,signal.SIGTERM)
            try:svc.wait(timeout=35)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):os.killpg(svc.pid,signal.SIGKILL)
                svc.wait(timeout=15)

def paired(job,paths,spool,serve=server):
    runs=[]
    need(list(paths)==['base','r3'] and paths['base']!=paths['r3'],'model identities')
    for arm,model in paths.items():
        print('starting',arm,flush=True)
        with serve(spool,model):
            with open(os.devnull,'w') as devnull, contextlib.redirect_stdout(devnull),contextlib.redirect_stderr(devnull):
                result=job.run(arm=arm,model='checked',port=8000)
            need(result['arm']==arm and result['complete'] is True,'incomplete arm')
            runs.append(result)
    result=dict(runs=runs,paired=job.compare())
    verify.verify(result)
    return result

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--evaluator',type=Path,default=HERE.parents[2]/'methods_eval')
    x=a.add_mutually_exclusive_group(required=True)
    x.add_argument('--check',action='store_true',help='local files only, no network or GPU')
    x.add_argument('--out',type=Path,help='new aggregate JSON report')
    a.add_argument('--offline',action='store_true',help='local Hub cache only')
    args=a.parse_args()
    need(hashlib.sha256((HERE/'plan.json').read_bytes()).hexdigest()==PROTOCOL,'plan mismatch')
    job=reader.Job(evaluator=args.evaluator.resolve(),seed=1)
    checks=job.preflight()
    need(checks['verified_vendor_files']==14 and checks['methods_inputs']==64,'preflight')
    if args.check:
        print(json.dumps(checks,sort_keys=True))
        return
    need(not args.out.exists() and args.out.parent.is_dir(),'supply a new output file')
    from huggingface_hub import snapshot_download
    paths={}
    for arm,(repo,rev) in MODELS.items():
        model=snapshot_download(repo,revision=rev,token=False,local_files_only=args.offline,
          allow_patterns=['*.safetensors','*.json','*.txt','*.jinja','*.model','*.py','*.tiktoken'])
        need(Path(model).name==rev,'Hub snapshot')
        paths[arm]=Path(model).absolute()
    with tempfile.TemporaryDirectory() as tmp:
        r=paired(job,paths,tmp)
        with args.out.open('x') as output:
            json.dump(r,output,indent=2,sort_keys=True,allow_nan=False)
            output.write('\n')
    print(json.dumps(verify.verify(r),sort_keys=True))
if __name__=='__main__':main()
