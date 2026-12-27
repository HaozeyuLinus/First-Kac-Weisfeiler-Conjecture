"""Run deterministic tests and compare their captured stdout to the archived results."""
from pathlib import Path
import os,sys,subprocess
from difflib import unified_diff
root=Path(__file__).resolve().parent
if sys.version_info < (3,10):
    raise RuntimeError("Please use Python 3.10 or later")
env=os.environ.copy()
env.pop("PYTHONOPTIMIZE",None)
env.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',PYTHONHASHSEED='0')
scripts=sorted((root/'tests').glob('*.py'))
if len(scripts)!=11 or {f.stem for f in scripts}!={f.stem for f in (root/'results').glob('*.txt')}:
    raise RuntimeError("The archive should contain eleven tests with matching output files")
for script in scripts:
    print('Running',script.name,flush=True)
    run=subprocess.run([sys.executable,str(script)],cwd=root,text=True,
                       stdout=subprocess.PIPE,check=True,env=env)
    dest=root/'results'/(script.stem+'.txt')
    previous=dest.read_text(encoding='utf-8')
    if previous!=run.stdout:
        print(''.join(unified_diff(previous.splitlines(True),run.stdout.splitlines(True))))
        raise RuntimeError("Output differs from archive")
    print('Passed',script.name,flush=True)
