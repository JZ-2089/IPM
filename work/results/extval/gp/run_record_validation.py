"""Log the actual final exported-record validation command and exit status."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
source=here/'validate_artifacts.py'
command=[sys.executable,'-X','utf8',str(source)]
started=datetime.datetime.now(datetime.timezone.utc).isoformat()
tic=time.perf_counter()
with (here/'record_validation.log').open('w',encoding='utf-8') as log:
    result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
entry=dict(stage='final_record_validator',command=command,exit_code=result.returncode,
           started_utc=started,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
           elapsed_seconds=time.perf_counter()-tic,
           source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
path=here/'additional_commands.json'
entries=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
entries.append(entry)
path.write_text(json.dumps(entries,indent=2)+'\n',encoding='utf-8')
print(json.dumps(entry,indent=2),flush=True)
print((here/'record_validation.log').read_text(encoding='utf-8'),flush=True)
raise SystemExit(result.returncode)
