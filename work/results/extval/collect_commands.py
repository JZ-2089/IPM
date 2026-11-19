"""Collect original command ledgers without hiding failures or inventing timestamps."""
from pathlib import Path
import json
from collections import Counter
import sys

HERE=Path(__file__).resolve().parent
TARGET=HERE/'ALL_COMMANDS_AND_EXIT_CODES.json'

def codes(value):
    result=[]
    if isinstance(value,dict):
        if 'exit_code' in value:result.append(value['exit_code'])
        for key,item in value.items():
            if key!='exit_code':result.extend(codes(item))
    elif isinstance(value,list):
        for item in value:result.extend(codes(item))
    return result

def main():
    ledgers={}
    for p in sorted(HERE.rglob('*')):
        if not p.is_file() or p==TARGET:continue
        if 'command' not in p.name.lower() or p.suffix not in ('.json','.jsonl'):continue
        if any(k in ('command_archives','__pycache__') for k in p.relative_to(HERE).parts):continue
        content=p.read_text(encoding='utf-8-sig')
        parsed=[json.loads(line) for line in content.splitlines() if line.strip()] if p.suffix=='.jsonl' else json.loads(content)
        ledgers[str(p.relative_to(HERE)).replace('\\','/')]=parsed
    assert 'ROOT_TOOL_COMMANDS.json' in ledgers
    exit_counts=Counter(str(c) for value in ledgers.values() for c in codes(value))
    result=dict(scope='Corrected extension stage only. Earlier v5 runs and imported-package audit ledgers remain in their original result folders.',
                note='Original source ledgers are preserved. More than one ledger can refer to the same invocation, so these counts are raw entries, not unique commands. Null timestamps are explicitly unrecorded.',
                raw_exit_code_entry_counts=dict(exit_counts),source_ledgers=ledgers,
                collection_command=dict(command=[sys.executable,*sys.argv],exit_code=0),
                packaging_command='make_bundle.py records its successful command and exit in bundle_verification.json after the archive is created.')
    TARGET.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(source_ledgers=len(ledgers),raw_exit_code_entries=dict(exit_counts))))

if __name__=='__main__':main()
