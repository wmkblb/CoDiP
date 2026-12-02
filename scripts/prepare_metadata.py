"""Copy bundled relative dataset metadata to DATA_ROOT; never overwrite existing files."""
from pathlib import Path
import argparse,shutil
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);a=p.parse_args()
for source in (ROOT/'metadata/datasets').rglob('*'):
    if not source.is_file():continue
    dest=a.data_root/source.relative_to(ROOT/'metadata/datasets')
    if dest.exists():print('KEEP',dest);continue
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest);print('COPIED',dest)
