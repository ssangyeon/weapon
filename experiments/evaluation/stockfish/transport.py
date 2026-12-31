"""Use the project's existing pinned SSH route to a dedicated rootless daemon only."""

from pathlib import Path
import json
import os
import shlex
import re
import subprocess as sp
from threading import BoundedSemaphore

SLOTS = BoundedSemaphore(4)

# One fixed SSH command. Docker arguments are read from stdin as JSON, never put
# into an SSH command string. No user/model text is run by the host shell.
REMOTE = """
import json,os,pwd,sys,socket,stat
uid=os.getuid()
if uid==0 or [pwd.getpwuid(uid).pw_name,socket.gethostname().split('.')[0]]!=sys.argv[1:]:
    sys.exit('Wrong Docker host')
path='/run/user/%d/docker.sock'%uid
s=os.stat(path)
if s.st_uid!=uid or not stat.S_ISSOCK(s.st_mode):
    sys.exit('Wrong Docker socket')
import subprocess
header,_,data=sys.stdin.buffer.read().partition(b'\\n')
args=json.loads(header)
if args[0] not in ['info','image','build','run','inspect','exec','rm','ps']:
    sys.exit('Unexpected Docker operation')
cli=os.path.expanduser('~/.local/bin/docker')
os.environ.pop('DOCKER_CONTEXT',None)
os.environ['DOCKER_HOST']='unix://'+path
if args[0]=='build':
    sys.exit(subprocess.run([cli,*args],input=data).returncode)
os.execv(cli,[cli,*args])
"""


def site():
    root = Path(os.environ["STOCKFISH_SITE"]).resolve()
    cfg = json.loads((root / "site.json").read_text())
    target = cfg["docker"]
    if not re.fullmatch(r"[a-z_][a-z0-9_-]*@[a-zA-Z0-9][a-zA-Z0-9_.-]*",target):
        raise ValueError("Provide a user@host for an isolated rootless worker")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*",cfg["hostname"]) or not 1<=int(cfg["docker_port"])<=65535:
        raise ValueError("Invalid pinned hostname or port")
    return root,cfg


def route():
    root,cfg=site()
    target=cfg["docker"]
    return [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oControlMaster=no",
        "-S",
        "none",
        "-oConnectTimeout=10",
        "-oStrictHostKeyChecking=yes",
        "-oUpdateHostKeys=no",
        "-oUserKnownHostsFile=" + str(root / "docker_known_hosts"),
        "-p",
        str(int(cfg["docker_port"])),
        target,
    ]


def remote_command(code):
    _,cfg=site()
    return shlex.join(["python3", "-I", "-u", "-c", code,cfg["docker"].split("@")[0],cfg["hostname"]])


def request(args, stdin=b"", timeout=90, check=True):
    remote = remote_command(REMOTE)
    with SLOTS:
        p = sp.run(
            route() + [remote],
            input=json.dumps(args).encode() + b"\n" + stdin,
            capture_output=True,
            timeout=timeout,
        )
    if p.returncode and (check or p.returncode == 255):
        raise RuntimeError(
            "Remote Docker "
            + args[0]
            + " failed: "
            + p.stderr.decode(errors="replace")[-450:]
        )
    return p


# One persistent multiplexed SSH channel for the entire generation run. No
# file transfer or credentials in the workers. Docker exec never uses shell=True.
WORKER = (
    REMOTE.split("import subprocess")[0]
    + """
import subprocess,base64,threading,concurrent.futures
cli=os.path.expanduser('~/.local/bin/docker')
os.environ.pop('DOCKER_CONTEXT',None)
os.environ['DOCKER_HOST']='unix://'+path
lock=threading.Lock()
start=threading.BoundedSemaphore(6)
def job(row):
    uid,args,deadline=json.loads(row)
    try:
        if args[0] not in ('info','image','run','inspect','rm','exec','ps'):
            raise ValueError('op')
        if args[0]=='run':start.acquire()
        try:
            p=subprocess.run([cli,*args],stdin=subprocess.DEVNULL,capture_output=True,timeout=deadline)
        finally:
            if args[0]=='run':start.release()
        result=[uid,p.returncode,base64.b64encode(p.stdout).decode(),base64.b64encode(p.stderr).decode()]
    except Exception as e:
        result=[uid,255,'',base64.b64encode(type(e).__name__.encode()).decode()]
    with lock:print(json.dumps(result),flush=True)
with concurrent.futures.ThreadPoolExecutor(32) as pool:
    for row in sys.stdin.buffer:pool.submit(job,row)
"""
)


class Channel:
    def __init__(self):
        import threading

        self.waiting = {}
        self.lock = threading.Lock()
        self.p = sp.Popen(
            route() + [remote_command(WORKER)],
            stdin=sp.PIPE,
            stdout=sp.PIPE,
        )
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        try:
            for line in self.p.stdout:
                ref, *rest = json.loads(line)
                with self.lock:
                    if ref in self.waiting:
                        self.waiting[ref].put(rest)
        finally:
            with self.lock:
                for q in self.waiting.values():
                    q.put(None)

    def request(self, args, timeout=90, check=True):
        import queue, uuid, base64

        ref = uuid.uuid4().hex
        q = queue.Queue()
        try:
            with self.lock:
                self.waiting[ref] = q
                self.p.stdin.write(json.dumps([ref, args, timeout]).encode() + b"\n")
                self.p.stdin.flush()
            result = q.get(timeout=timeout + 30)
            if result is None:
                raise ConnectionError("docker relay down")
            rc, out, err = result
            proc = sp.CompletedProcess(
                [args[0]], rc, base64.b64decode(out), base64.b64decode(err)
            )
            if rc and (check or rc == 255 and proc.stderr):
                raise RuntimeError(
                    "docker "
                    + args[0]
                    + " failed: "
                    + proc.stderr.decode(errors="replace")[-280:]
                )
            return proc
        finally:
            with self.lock:
                self.waiting.pop(ref, None)

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=120)
