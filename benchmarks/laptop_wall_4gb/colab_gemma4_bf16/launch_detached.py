import os
import signal
import subprocess
import time
from pathlib import Path

my_pid = os.getpid()

for pat in ("remote_gemma4_bf16_rust.py",):
    subprocess.run(["pkill", "-9", "-f", pat], check=False)

try:
    apps = subprocess.check_output(
        "nvidia-smi --query-compute-apps=pid --format=csv,noheader",
        shell=True,
        text=True,
    )
    for line in apps.splitlines():
        line = line.strip()
        if line.isdigit() and int(line) != my_pid:
            try:
                os.kill(int(line), signal.SIGKILL)
                print(f"[cleanup] Killed stale GPU PID={line}")
            except ProcessLookupError:
                pass
except Exception as exc:
    print(f"[cleanup] Warning checking compute apps: {exc}")

time.sleep(1.5)
print(
    subprocess.check_output(
        "nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader && free -h && df -h /content /tmp",
        shell=True,
        text=True,
    )
)

runner = Path("/content/remote_gemma4_bf16_rust.py")
assert runner.exists(), f"Missing runner: {runner}"

out_dir = Path("/content/cairn_gemma4_bf16")
out_dir.mkdir(parents=True, exist_ok=True)
log_path = out_dir / "run.log"
pid_path = out_dir / "runner.pid"

with log_path.open("wb") as lf:
    proc = subprocess.Popen(
        ["python3", str(runner)],
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
pid_path.write_text(str(proc.pid), encoding="utf-8")
print(f"[launched] Detached Gemma-4-E2B-it BF16 Rust PID={proc.pid} | log={log_path}")
