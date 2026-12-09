from pathlib import Path
import hashlib,shutil,zipfile,json
root=Path('/home/aicode/sherwin/TSFM/paper')
old=root/'manuscript.docx'
expected='a6b957c401286539d2206479be40c326b14ad218fa461ad75c7108b1962abbcb'
assert hashlib.sha256(old.read_bytes()).hexdigest()==expected,'Original manuscript changed; no replacement made'
out=root/'cce_revision_20261016'
with zipfile.ZipFile(root/'CCE_TEP_submission_20261016.zip') as z:
 assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
 z.extractall(out)
for name,sha in json.loads((out/'SHA256.json').read_text()).items():
 assert hashlib.sha256((out/name).read_bytes()).hexdigest()==sha,name
backup=root/'manuscript.BACKUP-before-CCE-revision-20261016.docx'
if backup.exists():assert hashlib.sha256(backup.read_bytes()).hexdigest()==expected
else:shutil.copy2(old,backup)
shutil.copy2(out/'manuscript_CCE_TEP.docx',root/'manuscript_CCE_TEP_20261016.docx')
shutil.copy2(out/'manuscript_CCE_TEP.docx',old)
print('Verified package, preserved original backup, updated paper/manuscript.docx')
print('New SHA256:',hashlib.sha256(old.read_bytes()).hexdigest())
