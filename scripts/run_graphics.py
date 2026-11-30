"""Run owned subprocesses together; Ctrl-C stops only processes started here."""
import os
import json
import fcntl
from pathlib import Path
import signal
import subprocess
import sys
import time
import shlex
import urllib.request
from urllib.parse import urlsplit

from dotenv import load_dotenv
from graphics_mcp.settings import local_url
from graphics_mcp.store import Store

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
load_dotenv(ROOT / ".env")
children = []
stopping = False


def stop(_signum=None, _frame=None):
    global stopping
    stopping = True


def spawn(command, cwd=ROOT):
    process = subprocess.Popen(command, cwd=cwd, start_new_session=True)
    children.append(process)
    return process


def healthy(url):
    try:
        with urllib.request.urlopen(url + "/api/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def active_studio(lock_path):
    try:
        record = json.loads(lock_path.read_text())
        port, instance = record["port"], record["instance"]
        if type(port) is not int or not 1 <= port <= 65535 or not isinstance(instance, str) or not instance:
            return None
        url = f"http://127.0.0.1:{port}/graphics/"
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=1) as response:
            if response.status == 200 and response.getheader("X-Text2Splat-Instance") == instance:
                return url
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, stop)

try:
    owner_lock = Path(os.getenv("GRAPHICS_DATA_DIR", ".graphics")).resolve() / "workflows" / ".lock"
    existing = active_studio(owner_lock)
    if existing:
        print(f"该数据目录的工作台已运行：{existing}", flush=True)
        sys.exit(0)
    if owner_lock.exists():
        with owner_lock.open("r+") as owner:
            try:
                fcntl.lockf(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit(f"已有 Agent 使用这个数据目录。运行 lsof {shlex.quote(str(owner_lock))} 查找 PID，再用 lsof -Pan -p <PID> -iTCP -sTCP:LISTEN 查看端口。")
    # The two MCPs share a database. Finish its initial WAL setup before starting either.
    Store(owner_lock.parent.parent)
    webscan_url = local_url(os.getenv("WEBSCAN_URL", "http://127.0.0.1:8787"))
    repo = Path(os.getenv("WEBSCAN_REPO", "../web-scan")).resolve()
    scan_python = repo / ".venv/bin/python"
    if not healthy(webscan_url):
        if scan_python.exists() and (repo / "webscan").is_dir():
            spawn([str(scan_python), "-m", "webscan", "--host", "127.0.0.1", "--port", str(urlsplit(webscan_url).port or 8787)], repo)
        else:
            print("web-scan 未启动：仍可生成概念图，3D 需要安装并启动本地 web-scan。", flush=True)
    for kind, env, default in [("creative", "CREATIVE_MCP_URL", "http://127.0.0.1:8766"), ("webscan", "WEBSCAN_MCP_URL", "http://127.0.0.1:8767")]:
        url = local_url(os.getenv(env, default))
        spawn([sys.executable, "-m", "graphics_mcp.server", kind, "--port", str(urlsplit(url).port)])
    spawn([sys.executable, "-m", "text2splat.app"])
    announced = False
    startup_deadline = time.monotonic() + 60
    while not stopping:
        exited = next((p for p in children if p.poll() is not None), None)
        if exited is not None:
            print(f"子服务已退出，请查看上方错误。如已有实例，可运行 lsof {shlex.quote(str(owner_lock))} 查找其 PID，再用 lsof -Pan -p <PID> -iTCP -sTCP:LISTEN 查看端口。", file=sys.stderr, flush=True)
            sys.exit(exited.returncode if exited.returncode > 0 else 1)
        if not announced:
            url = active_studio(owner_lock)
            if url:
                print(f"造物方舟工作台已就绪：{url}\n按 Ctrl-C 停止本次启动的服务。", flush=True)
                announced = True
            elif time.monotonic() >= startup_deadline:
                sys.exit("工作台启动超时，请查看上方服务日志。")
        time.sleep(0.5)
finally:
    for process in reversed(children):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + 10
    for process in reversed(children):
        try:
            process.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
