#!/usr/bin/env python3
"""Resume only mirroring after a rank-hint evaluation; keep frozen inputs intact."""
import argparse
from pathlib import Path
import deploy_sidreasoner_domain_rl_var_k as deployment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-path', required=True)
    parser.add_argument('--host', default='lyq@10.249.40.204')
    args = parser.parse_args()
    deployment.verify_runtime()
    if (deployment.OUT / 'deployment_control.json').exists():
        raise RuntimeError('A deployment stop request still exists')
    deployment.monitor(args, deployment.REMOTE_ROOT / 'runs/sidreasoner_domain_rl_var_k_20261016')


if __name__ == '__main__':
    main()
