"""Export exact source-verified 104-sector N6 strict physical production public release."""
from __future__ import annotations
import base64,hashlib,json,subprocess,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"staging/n6_104_strict_input_20261209"
REPO="ALRIER/On_the_public_impossibilityII"
TAG="n6-104sector-funded-bridge-48347724426-a1"
SOURCE_FILES=(
 "runtime/tasks/n6_funded_bilateral_bridge.py",
 "runtime/tasks/n6_104sector_funded_bridge_validation.py",
 "runtime/tasks/n6_funded_bridge_tests.py",
 ".github/workflows/n6-104sector-funded-bridge-gate.yml")
def sha(b:bytes)->str:return hashlib.sha256(b).hexdigest()
def run(*args):return subprocess.check_output(args,text=True)
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 original=OUT/"original";original.mkdir(exist_ok=True)
 desc=json.loads(run("gh","api",f"repos/{REPO}/releases/tags/{TAG}"))
 run("gh","release","download",TAG,"--repo",REPO,"--dir",str(original))
 files=[];assets=[];source=[]
 for a in sorted(desc["assets"],key=lambda x:x["name"]):
  p=original/a["name"];b=p.read_bytes()
  assert len(b)==a["size"] and a["digest"]=="sha256:"+sha(b)
  assets.append({"name":p.name,"size":len(b),"sha256":sha(b)})
  files.append((p,"original_release_assets/"+p.name))
 for name in SOURCE_FILES:
  p=ROOT/name;b=p.read_bytes()
  source.append({"path":name,"sha256":sha(b)})
  files.append((p,"public_source_snapshot/"+name))
 archive=OUT/"n6_104_strict_physical_original_evidence.tar.gz"
 with tarfile.open(archive,"w:gz") as tf:
  for p,name in files:tf.add(p,arcname=name,recursive=False)
 b=archive.read_bytes()
 m={
   "schema":"n6_104_strict_original_evidence_sha256_v1",
   "original_public_repo":REPO,"original_release_tag":TAG,
   "original_source_run":48347724426,"original_assets":assets,
   "source_snapshots":source,
   "archive_file":archive.name,"archive_sha256":sha(b),
   "archive_bytes":len(b),
   "public_staging_commit":run("git","rev-parse","HEAD").strip(),
   "source_8_anchor_real_economy_certified":False,
   "private_actions_computation_invoked":False
 }
 (OUT/"manifest.json").write_text(json.dumps(m,indent=2)+"\n")
 (OUT/"archive_bytes.b64").write_text(base64.b64encode(b).decode()+"\n")
 print(json.dumps({"original_release_assets":len(assets),
   "source_snapshots":len(source),"sha256":sha(b),
   "archive_bytes":len(b)},indent=2))
if __name__=="__main__":main()
