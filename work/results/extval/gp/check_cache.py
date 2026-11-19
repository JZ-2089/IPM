"""Record a no-fit check of the trusted local GP cache and its provenance."""
from pathlib import Path
import datetime
import hashlib
import json
import sys
import time
import traceback
import joblib
import run_harmonized_gp as gp

here=Path(__file__).resolve().parent
started=datetime.datetime.now(datetime.timezone.utc).isoformat();tic=time.perf_counter();exit_code=0
before=hashlib.sha256((here/'fixed_split_models.joblib').read_bytes()).hexdigest()
try:
    p,o,x,y=gp.load_data(gp.DEFAULT_DATA)
    result=gp.validate_fixed_bundle(joblib.load(here/'fixed_split_models.joblib'),p,o,x,y)
    assert result['status']=='PASS'
    assert before==hashlib.sha256((here/'fixed_split_models.joblib').read_bytes()).hexdigest()
except Exception:
    exit_code=1;traceback.print_exc()
entry=dict(stage='fixed_cache_validation',command=[sys.executable,'-X','utf8',str(Path(__file__).resolve())],
    exit_code=exit_code,started_utc=started,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    elapsed_seconds=time.perf_counter()-tic,model_refits=0,model_bundle_sha256=before,
    source_sha256=hashlib.sha256((here/'run_harmonized_gp.py').read_bytes()).hexdigest())
target=here/'additional_commands.json';entries=json.loads(target.read_text(encoding='utf-8'))
entries.append(entry);target.write_text(json.dumps(entries,indent=2)+'\n',encoding='utf-8')
print(json.dumps(entry,indent=2),flush=True)
raise SystemExit(exit_code)
