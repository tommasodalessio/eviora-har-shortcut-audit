import json, os, time, hashlib, urllib.request, urllib.error
UA = {"User-Agent": "Mozilla/5.0 (eviora-download)"}

def open_url(url, extra=None):
    wait = 60
    while True:
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(extra or {})}), timeout=120)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
            sleep = int(e.headers.get("Retry-After") or wait)
            print(f"HTTP {e.code}, aspetto {sleep} s", flush=True)
            time.sleep(sleep)
            wait = min(wait * 2, 1800)
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"errore di rete ({e}), riprovo tra {wait} s", flush=True)
            time.sleep(wait)
            wait = min(wait * 2, 1800)

rec = json.load(open_url("https://zenodo.org/api/records/22239523"))
for f in rec["files"]:
    name, size, url = f["key"], f["size"], f["links"]["self"]
    while (have := os.path.getsize(name) if os.path.exists(name) else 0) < size:
        print(f"scarico {name} ({size/1e9:.1f} GB), riparto da {have/1e9:.1f} GB", flush=True)
        try:
            with open_url(url, {"Range": f"bytes={have}-"} if have else None) as r, open(name, "ab" if have else "wb") as out:
                while chunk := r.read(8 << 20):
                    out.write(chunk)
        except Exception as e:
            print(f"interrotto ({e}), riprendo tra 60 s", flush=True)
            time.sleep(60)
    algo, ref = f["checksum"].split(":")
    h = hashlib.new(algo)
    with open(name, "rb") as fh:
        while chunk := fh.read(8 << 20):
            h.update(chunk)
    print(name, "OK" if h.hexdigest() == ref else "CHECKSUM SBAGLIATO: cancellalo e rilancia", flush=True)
    time.sleep(5)
print("FINITO", flush=True)
