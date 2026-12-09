"""N6 104-sector original immutable release + code SHA256 private-transfer staging."""
from __future__ import annotations
import base64,hashlib,json,subprocess,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"staging/n6_dec09_104_bridge"
REPO="ALRIER/On_the_public_impossibilityII"
TAG="n6-104sector-funded-bridge-48341502446-a1"
SOURCES=("runtime/tasks/n6_funded_bilateral_bridge.py",
"runtime/tasks/n6_104sector_funded_bridge_validation.py",
".github/workflows/n6-104sector-funded-bridge-gate.yml")
def sha(x):return hashlib.sha256(x).hexdigest()
def call(*x):return subprocess.check_output(x,text=True)
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 folder=OUT/"original";folder.mkdir(exist_ok=True)
 j=json.loads(call("gh","api",f"repos/{REPO}/releases/tags/{TAG}"))
 call("gh","release","download",TAG,"--repo",REPO,"--dir",str(folder))
 items=[];assets=[];snaps=[]
 for obj in sorted(j["assets"],key=lambda x:x["name"]):
  p=folder/obj["name"];b=p.read_bytes()
  assert obj["size"]==len(b) and obj["digest"]=="sha256:"+sha(b)
  assets.append({"name":p.name,"bytes":len(b),"sha256":sha(b)})
  items.append((p,"original_release_assets/"+p.name))
 for name in SOURCES:
  p=ROOT/name;snaps.append({"name":name,"sha256":sha(p.read_bytes())})
  items.append((p,"public_source_snapshot/"+name))
 archive=OUT/"n6_104_original_public_release_and_code.tar.gz"
 with tarfile.open(archive,"w:gz") as tf:
  for p,n in items:tf.add(p,arcname=n,recursive=False)
 b=archive.read_bytes()
 m={"schema":"n6_104_original_release_exact_sha256_v1",
    "original_tag":TAG,"source_repository":REPO,
    "original_assets":assets,"snapshots":snaps,
    "archive_file":archive.name,"archive_bytes":len(b),
    "archive_sha256":sha(b),
    "public_source_commit":call("git","rev-parse","HEAD").strip(),
    "scientific_eight_anchor_source_certified":False,
    "no_private_actions":True}
 (OUT/"manifest.json").write_text(json.dumps(m,indent=2)+"\n")
 (OUT/"archive_bytes.b64").write_text(base64.b64encode(b).decode()+"\n")
 print(json.dumps({"assets":len(assets),"sha256":sha(b),"bytes":len(b)},indent=2))
if __name__=="__main__":main()
