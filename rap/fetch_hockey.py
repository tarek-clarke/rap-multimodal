"""Fetch the Big Data Cup research files, not video or executable code."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

ROOT = Path("data/stathletes")
SPL = "Sport-Performance-Lab/SPL-Open-Data"
REV = "d510cc472f80efa867def667f6b3d806085cc94d"


def curl(url, *options):
    return subprocess.check_output(["curl", "-fsSL", "--proto", "=https",
        "--retry", "3", "--connect-timeout", "15", "--max-time", "240", *options, url])


def catalog():
    for year, count in [(2025, 10), (2026, 54)]:
        repo = f"bigdatacup/Big-Data-Cup-{year}"
        api = f"https://api.github.com/repos/{repo}"
        files = json.loads(curl(api+"/releases/tags/Data"))["assets"]
        if len(files) != count:
            raise ValueError("release changed; check file list")
        for a in files:
            name = a["name"]
            if Path(name).name != name or not name.endswith(".csv"):
                raise ValueError(name)
            yield f"{year}/{name}", a["browser_download_url"], a["size"], a.get("digest")
        for name in ("legal.md", "README.md"):
            yield f"{year}/{name}", f"https://raw.githubusercontent.com/{repo}/main/{name}", None, None
    tree = json.loads(curl(f"https://api.github.com/repos/{SPL}/git/trees/{REV}?recursive=1"))
    entries = [e for e in tree["tree"] if e["path"] in ("LICENSE", "hockey/goalie/README.md")
               or (e["path"].startswith("hockey/goalie/data/") and e["path"].endswith(".json"))]
    if len(entries) != 83:
        raise ValueError("incomplete goalie tree")
    for entry in entries:
        name = entry["path"]
        yield "2027/"+name, f"https://raw.githubusercontent.com/{SPL}/{REV}/{name}", entry["size"], "git:"+entry["sha"]


def fetch(entry):
    name, url, size, expected = entry
    dest = ROOT/name
    if not dest.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent) as temp:
        if not dest.exists():
            curl(url, "-o", temp.name)
        raw = (dest if dest.exists() else Path(temp.name)).read_bytes()
        digest = sha256(raw).hexdigest()
        if not raw or (size and len(raw) != size):
            raise ValueError("unexpected size: "+name)
        if expected and expected not in ("sha256:"+digest,
                "git:"+sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()):
            raise ValueError("digest mismatch: "+name)
        if name.endswith(".json"):
            json.loads(raw)
        if not dest.exists():
            dest.hardlink_to(temp.name)
    return dict(path=name, url=url, bytes=len(raw), sha256=digest, upstream=expected)


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch, list(catalog())))
    manifest = ROOT/"manifest.json"
    payload = json.dumps(sorted(results, key=lambda r:r["path"]), indent=2)+"\n"
    if manifest.exists():
        if manifest.read_text() != payload:
            raise ValueError("local data differs from existing manifest")
    else:
        with manifest.open("x") as f:
            f.write(payload)
    print(len(results), "files checked:", manifest)


if __name__ == "__main__":
    main()
