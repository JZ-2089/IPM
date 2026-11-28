"""Prepare verified source data and optional expanded evidence tables."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ARCHIVE = 'd6c710dbdfdb7ddcd4ea86775fd024bfe3287f0d39262cf12ea77086e553a87d'
URL = 'https://zenodo.org/api/records/7405335/files/fourchamber.tar.xz/content'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def ensure_data():
    archive = ROOT / 'data/fourchamber.tar.xz'
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive.write_bytes(response.read())
    assert digest(archive) == EXPECTED_ARCHIVE, 'The upstream archive checksum differs'
    import tarfile
    with tarfile.open(archive, 'r:xz') as t:
        source = {Path(q.name).name:t.extractfile(q).read() for q in t.getmembers() if q.isfile() and Path(q.name).name in ('parameters.csv','outputs.csv')}
    assert set(source) == {'parameters.csv','outputs.csv'}
    for name, content in source.items():
        for folder in (ROOT/'data/fourchamber', ROOT/'work/results/_runtime/data/fourchamber'):
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / name
            if path.exists():
                assert path.read_bytes() == content, f'Existing data must match the source: {path.relative_to(ROOT)}'
            else:
                path.write_bytes(content)
    return {'archive_sha256':EXPECTED_ARCHIVE, 'csv_sha256':{n:hashlib.sha256(b).hexdigest() for n,b in source.items()}}


def expand_records():
    manifest = ROOT / 'records/compressed_members.json'
    if not manifest.exists():
        raise SystemExit('Download and extract the complete v10-data-code release asset first.')
    rows = json.loads(manifest.read_text(encoding='utf-8'))
    for row in rows:
        source = ROOT / row['path']
        assert digest(source) == row['compressed_sha256']
        target = ROOT / row['expanded_path']
        if target.exists():
            assert digest(target) == row['expanded_sha256']
            continue
        with gzip.open(source,'rb') as src, target.open('wb') as dst:
            shutil.copyfileobj(src,dst)
        assert digest(target) == row['expanded_sha256']
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--materialize-records', action='store_true', help='Expand the four compressed joint case/draw CSVs for legacy audit scripts.')
    args = parser.parse_args()
    result = {'status':'PASS','source_data':ensure_data()}
    if args.materialize_records:
        result['expanded_tables'] = expand_records()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
