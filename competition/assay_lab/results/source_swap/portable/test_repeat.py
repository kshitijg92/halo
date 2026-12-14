"""Offline run of the two-arm host using the frozen reader's synthetic transport."""
from contextlib import contextmanager
from pathlib import Path
import socket,sys,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import repeat_swap as host
from tests import Transport

def run():
    job=host.reader.Job(Path(sys.argv[1]).resolve(),seed=1)
    used=[]
    @contextmanager
    def dummy(root,model):
        used.append(model)
        with patch.object(host.reader,'loopback_opener',return_value=Transport(job,model)):yield
    with patch.object(socket,'socket',side_effect=AssertionError('socket attempt')):
        data=host.paired(job,dict(base='base',r3='r3'),None,serve=dummy)
    if used!=['base','r3'] or not host.verify.verify(data)['verified']:raise RuntimeError('pair')
    print('Two synthetic arms passed with sockets disabled.')
if __name__=='__main__':run()
