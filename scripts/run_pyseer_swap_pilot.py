"""Single monitored Ceftriaxone selection; never dispatches remaining fits."""
import json
import subprocess
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/paper_elastic_net_selection'
OUT=BASE/'swap_pilot_ceftriaxone'

def main():
    OUT.mkdir(exist_ok=True);start=time.monotonic()
    command=json.loads((BASE/'split_01/Ceftriaxone/command.json').read_text())
    command.remove('--rm')
    command[command.index('--name')+1]='amr-pyseer-swap-pilot'
    command[command.index('--memory')+1]='4500m'
    command[command.index('--memory-swap')+1]='20g'
    command[command.index('--save-model')+1]='/workspace/experiments/paper_elastic_net_selection/swap_pilot_ceftriaxone/enet_model'
    (OUT/'command.json').write_text(json.dumps(command,indent=2))
    with (OUT/'coefficients.tsv').open('w') as stdout,(OUT/'pyseer.stderr.log').open('w') as stderr,(OUT/'memory.jsonl').open('w') as memory:
        process=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr)
        while process.poll() is None:
            result=subprocess.run(['docker','exec','amr-pyseer-swap-pilot','sh','-c',
                'for f in memory.current memory.peak memory.swap.current memory.swap.peak memory.events; do echo "$f"; cat /sys/fs/cgroup/$f; done'],capture_output=True,text=True)
            record=dict(seconds=time.monotonic()-start,reading=result.stdout,read_error=result.stderr)
            memory.write(json.dumps(record)+'\n');memory.flush()
            (OUT/'progress.json').write_text(json.dumps(dict(status='running',seconds=record['seconds'],latest_memory=record['reading'])))
            print('PILOT seconds',round(record['seconds']),record['reading'].replace('\n',' '),flush=True)
            try:process.wait(timeout=30)
            except subprocess.TimeoutExpired:pass
        inspection=subprocess.run(['docker','inspect','amr-pyseer-swap-pilot'],capture_output=True,text=True)
        (OUT/'container_inspect.json').write_text(inspection.stdout)
        status=dict(status='complete' if process.returncode==0 else 'failed',exit_code=process.returncode,seconds=time.monotonic()-start)
        (OUT/'progress.json').write_text(json.dumps(status))
        (OUT/'run_finished.json').write_text(json.dumps(status))
        print(json.dumps(status),flush=True)

if __name__=='__main__':main()
