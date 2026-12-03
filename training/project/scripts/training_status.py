import _bootstrap
import argparse
import time
from pathlib import Path
from laya_usersim.monitor import update_monitor

p=argparse.ArgumentParser();p.add_argument('--watch',type=float,default=0);a=p.parse_args()
while True:
    update_monitor(_bootstrap.ROOT)
    print((_bootstrap.ROOT/'results/training_monitor.md').read_text(),flush=True)
    if not a.watch:break
    time.sleep(max(1,a.watch))
