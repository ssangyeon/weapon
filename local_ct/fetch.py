"""Download just the pinned model/tokenizer and KodCode train shards. Verify HF LFS hashes."""
import hashlib, os, pathlib, requests, concurrent.futures, time
P = pathlib.Path
def get(entry):
    slug,rev,name,target,meta=entry
    url=f'https://huggingface.co/{slug}/resolve/{rev}/{name}'
    out=P(target)/name
    out.parent.mkdir(exist_ok=True,parents=True)
    sha=meta.get('lfs',{}).get('sha256')
    def valid(f):
        if not f.exists() or f.stat().st_size!=meta['size']: return False
        if sha:
            with f.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()==sha
        return hashlib.sha1(f'blob {meta["size"]}\0'.encode()+f.read_bytes()).hexdigest()==meta["blobId"]
    if valid(out): return
    tmp=out.with_name(out.name+'.part')
    for attempt in range(5):
        try:
            offset=tmp.stat().st_size if tmp.exists() else 0
            if offset>=meta['size']: offset=0
            with requests.get(url, headers={'Range':f'bytes={offset}-'} if offset else {},timeout=(15,120),stream=True) as r:
                r.raise_for_status()
                with tmp.open('ab' if r.status_code==206 and offset else 'wb') as f:
                    for block in r.iter_content(2**22): f.write(block)
            if not valid(tmp):raise ValueError('integrity check failed')
            tmp.replace(out);print('verified',name,meta['size'],flush=True)
            return
        except Exception as e:
            print('retry',name,attempt,type(e).__name__,flush=True)
            if attempt==4: raise RuntimeError(name) from None
            time.sleep(2**attempt)
jobs=[]
for kind,repo,rev,path in [('models','openai/gpt-oss-20b','6cee5e81ee83917806bbde320786a8fb61efebee','models/gpt-oss-20b'),('datasets','KodCode/KodCode-V1','97d81f0695ddd7c5c02bfe16436db9a17a4a21e5','data/kodcode_v1')]:
    d=requests.get(f'https://huggingface.co/api/{kind}/{repo}/revision/{rev}?blobs=true',timeout=20)
    d.raise_for_status()
    for meta in d.json()['siblings']:
        name=meta['rfilename']
        if ('/' not in name and not name.startswith('.')) or name.startswith('data/train-'):
            jobs.append((('datasets/' if kind=='datasets' else '')+repo,rev,name,path,meta))
assert sum(x[2].endswith('parquet') for x in jobs)==15
with concurrent.futures.ThreadPoolExecutor(6) as pool: list(pool.map(get,jobs))
print('Complete',len(jobs))
