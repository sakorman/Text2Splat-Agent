"""Exercise the launcher with isolated loopback ports and a fresh data directory."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[2]


def launcher_env(tmp_path):
    with ExitStack() as stack:
        ports = []
        for _ in range(5):
            listener = stack.enter_context(socket.socket())
            listener.bind(("127.0.0.1", 0))
            ports.append(listener.getsockname()[1])
    env = dict(os.environ, GRAPHICS_DATA_DIR=str(tmp_path), PORT=str(ports[0]),
               CREATIVE_MCP_URL=f"http://127.0.0.1:{ports[1]}", WEBSCAN_MCP_URL=f"http://127.0.0.1:{ports[2]}",
               WEBSCAN_URL=f"http://127.0.0.1:{ports[3]}", WEBSCAN_REPO=str(tmp_path / "missing"),
               ZHIPU_API_KEY="", ALLOW_PAID="false")
    return env, ports[4]


def test_second_launch_finds_existing_studio_on_another_port(tmp_path):
    env, alternate = launcher_env(tmp_path)
    command = [sys.executable, str(ROOT / "scripts/run_graphics.py")]
    url = f"http://127.0.0.1:{env['PORT']}/graphics/"
    with (tmp_path / "first.log").open("w+") as log:
        first = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 45
            while "工作台已就绪" not in (tmp_path / "first.log").read_text():
                assert first.poll() is None and time.monotonic() < deadline
                time.sleep(0.1)
            second = subprocess.run(command, env=dict(env, PORT=str(alternate)), capture_output=True,
                                    text=True, timeout=20)
            assert second.returncode == 0 and url in second.stdout
            assert f":{alternate}/graphics/" not in second.stdout
            with urllib.request.urlopen(url, timeout=3) as response:
                assert response.status == 200 and b'create-form' in response.read()
        finally:
            if first.poll() is None:
                first.send_signal(signal.SIGTERM)
            first.wait(timeout=25)


def test_unidentified_owner_fails_without_advertising_an_address(tmp_path):
    env, _ = launcher_env(tmp_path)
    directory = tmp_path / "workflows"
    directory.mkdir()
    with (directory / ".lock").open("w") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        run = subprocess.run([sys.executable, str(ROOT / "scripts/run_graphics.py")], env=env,
                             capture_output=True, text=True, timeout=30)
    assert run.returncode != 0
    assert "/graphics/" not in run.stdout and "lsof" in run.stderr
