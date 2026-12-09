"""N6 Dec 9 prospective capacity repair + funded bridge: exact public evidence backup.

Export original bytes from already immutable public Releases, assert each
GitHub SHA256 digest, preserve code and workflow snapshots for Test3 archival.
No private GitHub Actions or access to the confidential original model.
"""
from __future__ import annotations
import base64,hashlib,json,subprocess,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"staging"/"n6_dec09_source_evidence"
REPO="ALRIER/On_the_public_impossibilityII"
TAGS=("n6-payment-capacity-repair-48339698897-a1",
      "n6-fundedsupplier-bridge-test-48340279515-a1")
SOURCES=(
 "runtime/tasks/n5_clearing_engine.py",
 "runtime/tasks/n6_payment_capacity_repair_pilot.py",
 "runtime/tasks/n6_funded_bilateral_bridge.py",
 "runtime/tasks/n6_funded_bridge_tests.py",
 ".github/workflows/n6-payment-capacity-repair-pilot.yml",
 ".github/workflows/n6-funded-bilateral-bridge-tests.yml")
def sha(b):return hashlib.sha256(b).hexdigest()
def run(*a):return subprocess.check_output(a,text=True)
def main():
  OUT.mkdir(parents=True,exist_ok=True)
  entries=[];releases=[]
  for tag in TAGS:
    original=OUT/"original"/tag
    original.mkdir(parents=True,exist_ok=True)
    meta=json.loads(run("gh","api",f"repos/{REPO}/releases/tags/{tag}"))
    run("gh","release","download",tag,"--repo",REPO,"--dir",str(original))
    assets=[]
    for a in sorted(meta["assets"],key=lambda r:r["name"]):
      p=original/a["name"];b=p.read_bytes()
      assert a["size"]==len(b) and a["digest"]=="sha256:"+sha(b)
      assets.append({"name":a["name"],"size":len(b),"sha256":sha(b)})
      entries.append((p,"original_release_assets/"+tag+"/"+a["name"]))
    releases.append({"tag":tag,"assets":assets})
  snapshots=[]
  for rel in SOURCES:
    p=ROOT/rel
    snapshots.append({"name":rel,"sha256":sha(p.read_bytes())})
    entries.append((p,"source_and_workflow_snapshot/"+rel))
  archive=OUT/"n6_dec09_two_original_releases_and_sources.tar.gz"
  with tarfile.open(archive,"w:gz") as tf:
    for p,name in entries:tf.add(p,arcname=name,recursive=False)
  data=archive.read_bytes()
  manifest={
   "schema":"n6_dec09_two_original_releases_exact_backup_v1",
   "repository":REPO,
   "original_release_tags":list(TAGS),
   "original_release_manifests":releases,
   "source_and_workflow_snapshots":snapshots,
   "archive_file":archive.name,
   "archive_size_bytes":len(data),
   "archive_sha256":sha(data),
   "public_head_git_sha":run("git","rev-parse","HEAD").strip(),
   "private_repo_scientific_compute_ran":False,
   "original_eight_anchor_parity_certified":False,
   "source_economy_status":"legacy valid, new coupling experimental"
  }
  (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
  (OUT/"archive_bytes.b64").write_text(base64.b64encode(data).decode()+"\n")
  print(json.dumps({"original_release_asset_count":sum(len(q["assets"]) for q in releases),
         "source_snapshot_count":len(snapshots),
         "archive_sha256":sha(data),
         "archive_bytes":len(data)},indent=2))
if __name__=="__main__":main()
