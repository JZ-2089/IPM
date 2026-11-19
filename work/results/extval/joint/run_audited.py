"""Run a local joint-audit script with a durable command, exit and console log."""

import json
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: run_audited.py local_script.py [arguments]")
    target = (HERE / sys.argv[1]).resolve()
    if target.parent != HERE or not target.is_file() or target.suffix != ".py":
        raise SystemExit("Only existing Python scripts in this joint-audit folder can be run")
    start = time.time()
    command = [sys.executable, "-u", "-X", "utf8", str(target), *sys.argv[2:]]
    log_path = HERE / f"console_{target.stem}_{time.time_ns()}.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
    record = {"argv": command, "cwd": str(Path.cwd()), "start_unix": start,
              "elapsed_seconds": time.time() - start, "exit_code": code,
              "console_log": log_path.name}
    with (HERE / "maintenance_commands.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
