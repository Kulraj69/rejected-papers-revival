#!/usr/bin/env python3
"""Uploads the astro-data store to the private Supabase Storage bucket "astro-data" (project kulrajbuilds).

Resumable and idempotent: objects already in the bucket with the same size are skipped, everything else is
uploaded in small batches, and each uploaded object is downloaded back and checked (size + sha256).

Credentials: the script reads SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY (or SUPABASE_SECRET_KEY) from the
environment. It never prints them. The Supabase MCP connector has no Storage upload tool and does not hand out
these keys, so without them the script stops and says what is missing.

usage:
  python scripts/upload_supabase.py --plan      # build/refresh the compressed upload list, no upload
  python scripts/upload_supabase.py             # upload (resumes), batch size 5
  python scripts/upload_supabase.py --batch 3 --limit 10
"""
import argparse, csv, glob, gzip, hashlib, os, sys, time
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE = os.path.join(ROOT, '.upload_stage')
LIST = os.path.join(STAGE, 'upload_list.tsv')
STATE = os.path.join(STAGE, 'upload_state.csv')
BUCKET = 'astro-data'
MAX_OBJECT = 50 * 1024 * 1024      # free-plan per-file limit

def sha256_bytes(b): return hashlib.sha256(b).hexdigest()
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()

def gz(src, dst):
    with open(src, 'rb') as a, gzip.GzipFile(dst, 'wb', compresslevel=6, mtime=0) as b:
        for c in iter(lambda: a.read(1 << 20), b''): b.write(c)

def build_list():
    """Compress text tables/JSON/logs with gzip (deterministic), keep binary files (npz, npy, png, FITS cutouts) as is.
    Object key = path in the store (+ .gz when compressed)."""
    os.makedirs(os.path.join(STAGE, 'gz'), exist_ok=True)
    rows = []
    files = []
    for f in glob.glob(os.path.join(ROOT, '**/*'), recursive=True):
        rel = os.path.relpath(f, ROOT)
        if os.path.isdir(f) or rel.startswith('.upload_stage') or rel.endswith('.part') or '__pycache__' in rel: continue
        if rel.startswith(('fetch_run', 'scratch/', 'raw/exoplanet_archive/snapshots_')): continue
        files.append(rel)
    for rel in sorted(files):
        src = os.path.join(ROOT, rel)
        if rel.endswith(('.csv', '.json', '.txt', '.md', '.py', '.tsv')) and not rel.endswith('.gz'):
            dst = os.path.join(STAGE, 'gz', rel.replace('/', '__') + '.gz'); gz(src, dst)
            rows.append((rel + '.gz', dst, rel))
        else:
            rows.append((rel, src, rel))
    with open(LIST, 'w') as f:
        f.write('object_key\tlocal_path\tsource_path\tbytes\tsha256\tsource_bytes\n')
        for key, local, src in rows:
            f.write(f'{key}\t{local}\t{src}\t{os.path.getsize(local)}\t{sha256_file(local)}\t{os.path.getsize(os.path.join(ROOT, src))}\n')
    return rows

def load_list():
    with open(LIST) as f: return list(csv.DictReader(f, delimiter='\t'))

def creds():
    url = os.environ.get('SUPABASE_URL'); key = os.environ.get('SUPABASE_SERVICE_ROLE_KEY') or os.environ.get('SUPABASE_SECRET_KEY')
    return url, key

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--plan', action='store_true'); ap.add_argument('--batch', type=int, default=5)
    ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    build_list(); items = load_list()
    total = sum(int(i['bytes']) for i in items)
    big = [i for i in items if int(i['bytes']) > MAX_OBJECT]
    print(f'{len(items)} objects, {total / 1e6:.1f} MB; {len(big)} over the {MAX_OBJECT // 2**20} MB per-file limit')
    for i in big: print('  TOO BIG, needs splitting:', i['object_key'])
    if a.plan: return
    url, key = creds()
    if not url or not key:
        print('BLOCKED: no Supabase Storage credentials in the environment (SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY). '
              'Nothing uploaded.'); sys.exit(2)
    s = requests.Session(); s.headers.update({'Authorization': f'Bearer {key}', 'apikey': key})
    # list what is already in the bucket (recursive, resumable)
    existing = {}
    prefixes = ['']
    while prefixes:
        p = prefixes.pop(); off = 0
        while True:
            r = s.post(f'{url}/storage/v1/object/list/{BUCKET}', json={'prefix': p, 'limit': 1000, 'offset': off}, timeout=60); r.raise_for_status()
            page = r.json()
            for o in page:
                name = p + o['name']
                if o.get('id') is None: prefixes.append(name + '/')
                else: existing[name] = (o.get('metadata') or {}).get('size')
            if len(page) < 1000: break
            off += 1000
    done = {}
    if os.path.exists(STATE):
        with open(STATE) as f: done = {r['object_key']: r for r in csv.DictReader(f)}
    todo = [i for i in items if not (i['object_key'] in existing and str(existing[i['object_key']]) == i['bytes'])]
    print(f'{len(items) - len(todo)} already uploaded with matching size; {len(todo)} to upload')
    if a.limit: todo = todo[:a.limit]
    results = dict(done)
    for b in range(0, len(todo), a.batch):
        for i in todo[b:b + a.batch]:
            data = open(i['local_path'], 'rb').read()
            ctype = 'application/gzip' if i['object_key'].endswith('.gz') else 'application/octet-stream'
            r = s.post(f'{url}/storage/v1/object/{BUCKET}/{i["object_key"]}', data=data,
                       headers={'Content-Type': ctype, 'x-upsert': 'false'}, timeout=600)
            if r.status_code == 409 or (r.status_code == 400 and 'Duplicate' in r.text):
                status = 'exists'
            elif r.ok: status = 'uploaded'
            else:
                print('  FAIL', i['object_key'], r.status_code, r.text[:200]); status = 'failed'
            v = s.get(f'{url}/storage/v1/object/{BUCKET}/{i["object_key"]}', timeout=600)
            ok = v.ok and len(v.content) == int(i['bytes']) and sha256_bytes(v.content) == i['sha256']
            results[i['object_key']] = dict(object_key=i['object_key'], status=status, verified=ok, bytes=i['bytes'], sha256=i['sha256'])
            print(f'  {status:8s} verified={ok} {i["object_key"]}', flush=True)
        with open(STATE, 'w', newline='') as f:
            w = csv.DictWriter(f, ['object_key', 'status', 'verified', 'bytes', 'sha256']); w.writeheader(); w.writerows(results.values())
        time.sleep(1)
    n_ok = sum(1 for r in results.values() if str(r['verified']) == 'True')
    print(f'done: {n_ok}/{len(items)} objects verified')

if __name__ == '__main__': main()
