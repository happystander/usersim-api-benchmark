#!/usr/bin/env python3
"""Start the frozen author-split reproduction as a persistent owned process."""
from pathlib import Path
import os
import subprocess
import sidreasoner_reproduction_common as c
from run_amazon_tiger_decider_rerank_migrated import bind_child_identity, same_process


def main():
    c.OUT.mkdir(parents=True,exist_ok=True)
    path=c.OUT/'controller_launch.json'
    if path.exists():
        previous=c.read(path)
        if same_process(previous['process_identity']):
            print({'status':'already_running','pid':previous['process_identity']['pid']});return
    script=c.ROOT/'scripts/run_sidreasoner_tiger_decider.py'
    command=[str(c.PYTHON),'-B',str(script)]
    with (c.OUT/'controller.log').open('a',buffering=1) as log:
        process=subprocess.Popen(command,cwd=c.ROOT,env=c.environment(()),stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    parent=bind_child_identity(process,command,script)
    c.require(parent is not None,'Controller exited before ownership binding')
    record={'time':c.now(),'command':command,'process_identity':parent}
    c.atomic_json(path,record);print(record)


if __name__=='__main__':main()
