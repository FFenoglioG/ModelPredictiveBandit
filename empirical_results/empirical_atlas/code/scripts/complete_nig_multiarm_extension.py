"""Finish this one running campaign, then analyze and publish its results."""
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mpb.investigation.nig_multiarm_extension import OUT,load
from mpb.investigation.nig_article_study import atomic_json

if __name__=='__main__':
    guard=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())])
    try:
        atomic_json(OUT/'campaign.json',dict(status='running',phase='simulation',supervisor_pid=os.getpid()))
        while load(OUT/'progress.json')['status']!='complete':
            time.sleep(15)
        atomic_json(OUT/'campaign.json',dict(status='running',phase='analysis',supervisor_pid=os.getpid()))
        subprocess.run([sys.executable,str(ROOT/'scripts/report_nig_multiarm_extension.py')],check=True)
        atomic_json(OUT/'campaign.json',dict(status='running',phase='atlas',supervisor_pid=os.getpid()))
        subprocess.run([sys.executable,str(ROOT/'scripts/publish_nig_multiarm_extension.py')],check=True)
    except BaseException as error:
        atomic_json(OUT/'campaign.json',dict(status='failed',error=repr(error)))
        raise
    finally:
        guard.terminate();guard.wait()
