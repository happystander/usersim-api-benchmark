"""Download pinned public assets; avoid fetching a 3.2 GB caption file for 7583 items."""
import csv
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LOCK=json.loads((ROOT/'configs/model_lock.json').read_text())


def download(url,path,byte_range=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return
    partial=path.with_suffix(path.suffix+'.partial')
    cmd=['curl','--fail','--location','--retry','3','--max-time','1800','--silent','--show-error',url,'--output',str(partial)]
    if byte_range:cmd+=['--range',byte_range]
    subprocess.run(cmd,check=True)
    partial.replace(path)


def main():
    raw=ROOT/'data/raw';raw.mkdir(parents=True,exist_ok=True)
    archive=raw/'KuaiRand-Pure.tar.gz'
    download('https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz',archive)
    if hashlib.md5(archive.read_bytes()).hexdigest()!='0820331067a3784d9691136f772b35a7':raise ValueError('KuaiRand checksum mismatch')
    if not (raw/'KuaiRand-Pure/data/log_random_4_22_to_5_08_pure.csv').exists():
        with tarfile.open(archive) as tf:tf.extractall(raw,filter='data')
    caption=raw/'captions_prefix.csv'
    if not caption.exists():
        ranged=raw/'captions_2mb.range'
        source='https://zenodo.org/records/18159199/files/kuairand_video_captions.csv'
        download(source,ranged,'0-2000000')
        records=list(csv.DictReader(io.StringIO(ranged.read_bytes().decode('utf-8',errors='ignore'))))[:-1]
        records=[r for r in records if int(r['final_video_id'])<7583]
        if {int(r['final_video_id']) for r in records}!=set(range(7583)):raise ValueError('Caption range does not cover candidate pool')
        with caption.open('w') as f:
            w=csv.DictWriter(f,fieldnames=['final_video_id','caption','show_cover_text','duration']);w.writeheader();w.writerows(records)
        (raw/'captions_provenance.json').write_text(json.dumps({'source':source,'http_range':'bytes=0-2000000','rows':len(records),'sha256':hashlib.sha256(caption.read_bytes()).hexdigest(),'full_source_checksum_verified':False},indent=2)+'\n')
    model=ROOT/'models/laya-multilingual'
    files=['model.safetensors','rl_agent_config.json','encoder/config.json','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json']
    for name in files:
        download(f'https://huggingface.co/{LOCK["model"]}/resolve/{LOCK["revision"]}/{name}',model/name)
    (ROOT/'configs/assets.sha256.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [archive,caption]+[model/name for name in files]},indent=2)+'\n')
    print('Assets present; archive MD5 verified; caption ID/duration check runs during preparation.')


if __name__=='__main__':main()
