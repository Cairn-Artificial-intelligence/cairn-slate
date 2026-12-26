import os
import subprocess
from pathlib import Path

out_dir = Path("/content/cairn_gemma4_bf16")
pid_file = out_dir / "runner.pid"
status_file = out_dir / "job_status.json"
log_file = out_dir / "run.log"

pid = int(pid_file.read_text().strip()) if pid_file.exists() else None
alive = False
if pid:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False

print(f"PID={pid} alive={alive}")
print(
    "GPU:",
    subprocess.check_output(
        "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
        shell=True,
        text=True,
    ).strip(),
)
if status_file.exists():
    print("STATUS:", status_file.read_text(encoding="utf-8").strip())
if log_file.exists():
    lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"--- LOG TAIL ({len(lines)} lines total) ---")
    print("\n".join(lines[-35:]))
