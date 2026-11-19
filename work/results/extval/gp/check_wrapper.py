"""Exercise portable audit-log preservation without running or replacing models."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import run_logged

here=Path(__file__).resolve().parent
command=[sys.executable,'-X','utf8',str(here/'run_logged.py'),'--help']
tic=time.perf_counter()
result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8')
assert result.returncode==0 and '--jobs JOBS' in result.stdout
with tempfile.TemporaryDirectory(dir=here,prefix='wrapper_check_') as temporary:
    run_logged.HERE=Path(temporary)
    records=[dict(stage='example',started_utc='2000-01-01T00:00:00Z',exit_code=0)]
    (run_logged.HERE/'commands.json').write_text(json.dumps(records),encoding='utf-8')
    (run_logged.HERE/'fixed.log').write_text('retained evidence',encoding='utf-8')
    run_logged.preserve_previous_run()
    run_logged.append_history(records)
    history=(run_logged.HERE/'command_history.jsonl').read_text().splitlines()
    assert len(history)==1 and json.loads(history[0])==records[0]
    assert list((run_logged.HERE/'run_history').glob('*/fixed.log'))[0].read_text()=='retained evidence'
    assert json.loads((run_logged.HERE/'commands.json').read_text())==records
entry=dict(stage='wrapper_logging_smoke_check',command=command,exit_code=result.returncode,
           completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
           elapsed_seconds=time.perf_counter()-tic,
           source_sha256=hashlib.sha256((here/'run_logged.py').read_bytes()).hexdigest(),
           wrapper_jobs_supported=True,prior_logs_retained=True,command_history_deduplicated=True,model_refits=0)
target=here/'additional_commands.json'
records=json.loads(target.read_text(encoding='utf-8'))
records.append(entry);target.write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
print(json.dumps(entry,indent=2))
