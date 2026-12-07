"""Check reviewed paths in the Git index, reachable history and Pages output.
Run from the repository root after building the site. Not a rights determination.
"""
from functools import lru_cache
import hashlib
import json
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path

def git(*args):
    return subprocess.check_output(["git", *args])

def need(ok, message):
    if not ok:
        raise ValueError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

allow = set(Path("tools/release-files.txt").read_text().splitlines())
base = "/SQA3D-C/"
repo = "https://github.com/ihuchao/SQA3D-C"
page = "https://ihuchao.github.io" + base
dist = Path("website/dist")
binary = "sqa3dc_compound/synthetic_fixture/synthetic_rc.npz"
patterns = {
    "local path": r"(?i)(?:\b[a-z]:[\\/](?:users|server|tools|projects?)[\\/]|/(?:home|Users)/[\w.-]+/)",
    "credential": r"(?:gh[pousr]_[a-zA-Z0-9]{20,}|github_pat_\w{30,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-[A-Za-z0-9_-]{32,}|https?://[^\s/:]+:[^\s/@]+@)",
    "private IP": r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b",
    "real QA rows": r'"(?:question_id|question|situation)"\s*:\s*(?:"[^"\n]{8,}"|\d+)',
    "private rows": r'"scene_id"\s*:\s*"scene\d{4}_\d\d"',
}
email = r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}"
def scan(name, data, commit=False):
    if name == binary:
        need(sha(data)=="dd0d787dd328a4bfe2e56151113a4d4984df2abdcacf179ebbeecb5110875c8f","wrong synthetic fixture")
        return
    need(len(data)<2_000_000 and b"\0" not in data,name+": oversized or binary")
    txt = data.decode("utf8")
    for kind, pattern in patterns.items():
        target=txt
        if kind=="private IP" and name.startswith("dist/_astro/") and name.endswith(".js"):
            # Three's UUID lookup contains all 256 hex bytes separated by dots.
            target=txt.replace(".".join(format(i,"02x") for i in range(256)), "HEX_TABLE")
        need(not re.search(pattern, target), name+": "+kind)
    for line in txt.splitlines():
        if "@" not in line:
            continue
        for address in re.findall(email, line):
            public_service = address == ("noreply" + "@github.com") and re.fullmatch(
                r"(author|committer) (GitHub|web-flow) <noreply@github\.com> \d+ [+-]\d{4}", line
            )
            need(commit and (address.endswith("@users.noreply.github.com") or public_service), name+": email")
    if name=="public_metadata/v1_output_checksums.json":
        # Reviewable project-output QC only: no scene names, question IDs, paths or payloads.
        from prepare_scene_settings import check_index
        check_index(json.loads(txt))
    if name.endswith(".jsonl"):
        need(name.startswith(("sqa3dc_compound/registry/settings_", "sqa3dc_compound/synthetic_fixture/toy_")), name)
        if "/toy_" in name:
            need(all(json.loads(line)["fixture_only"] is True for line in txt.splitlines()),name)
    if name.endswith("/scene.json"):
        need(json.loads(txt)["synthetic"] is True,name)

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=set()
        self.targets=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if "id" in attrs:
            need(attrs["id"] not in self.ids, "duplicate id")
            self.ids.add(attrs["id"])
        for key in ("href","src"):
            if key in attrs:self.targets.append(attrs[key])

def check_site():
    outputs={}
    public_assets = {n.removeprefix("website/public/") for n in allow if n.startswith("website/public/")}
    for path in dist.rglob("*"):
        need(not path.is_symlink(),str(path))
        if not path.is_file():continue
        n=path.relative_to(dist).as_posix()
        need(n in public_assets or n in ("index.html","NOTICES.txt") or re.fullmatch(r"_astro/[\w.-]+\.(css|js)",n),n)
        data=path.read_bytes()
        scan("dist/"+n,data)
        outputs[n]=sha(data)
    for n in public_assets:
        need(outputs[n]==sha(git("show",":website/public/"+n)),n)
    html=(dist/"index.html").read_text(encoding="utf8")
    for fact in ("NOT_EVALUATED","R5_UNVERIFIED","Paper link forthcoming","1,008","1,098","Synthetic illustration","Geometry diagnostics"):
        need(fact in html,fact)
    parser=Links()
    parser.feed(html)
    for target in parser.targets:
        if target in (repo,page,"https://github.com/ScanNet/ScanNet","https://github.com/SilongYong/SQA3D",
                      "https://github.com/djiajunustc/3D-LLaVA","https://github.com/embodied-generalist/embodied-generalist"):continue
        if target.startswith("#"):need(target[1:] in parser.ids,target)
        elif target.startswith(repo+"/blob/main/"):need(target[len(repo+"/blob/main/"):] in allow,target)
        else:need(target.startswith(base) and target[len(base):] in outputs,target)
    return outputs,parser.targets

@lru_cache(maxsize=1)
def archived_demo():
    # Removed v2 frames are allowed in history only, by reviewed path AND bytes.
    raw = git("show", "911f50799b3f959a9e14605d6c500b2016e4d660:website/public/demo/index.json")
    need(sha(raw) == "b7657474ecec2f1c88942d8750cd013b3e11b3535bc04890cea11ef9080c40c9", "v2 archive pin")
    return {"website/public/demo/"+f["url"]: f["sha256"]
            for scene in json.loads(raw)["scenes"] for f in scene["frames"]}


def main():
    files=git("ls-files","-z").decode().rstrip("\0").split("\0")
    need(set(files)==allow,"index differs from reviewed paths: "+repr(set(files)^allow))
    checked={}
    for name in files:
        need(not Path(name).is_symlink(),name)
        data=git("show",":"+name)
        scan(name,data)
        need(data==Path(name).read_bytes(),name+": worktree differs from index")
        checked[name]=sha(data)
    commits=git("rev-list","--all").decode().splitlines()
    seen=set()
    for c in commits:
        scan(c,git("cat-file","commit",c),True)
        for row in git("ls-tree","-rz",c).decode().rstrip("\0").split("\0"):
            meta,name=row.split("\t")
            mode,kind,oid=meta.split()
            need(mode in ("100644","100755") and kind=="blob",name)
            if (oid,name) not in seen:
                data=git("cat-file","blob",oid)
                need(name in allow or (name.startswith("website/public/demo/scenes/")
                    and archived_demo().get(name)==sha(data)),name)
                scan(name,data)
            seen.add((oid,name))
    outputs,targets=check_site()
    print(json.dumps(dict(status="PASS",findings=0,index=checked,commits=commits,history_blobs=len(seen),dist=outputs,links=targets),indent=2))

if __name__=="__main__":main()
