"""Fetch only the pinned public checkpoints. No corpus access."""
import json
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]


def main():
    models = json.loads((ROOT / "configs/models.json").read_text())["models"]
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    for name, cfg in models.items():
        dest = ROOT / "models/base" / name
        dest.mkdir(exist_ok=True, parents=True)
        for file in cfg["files"]:
            path = dest / file
            if path.exists() and (dest / "revision").is_file() and (dest / "revision").read_text() == cfg["revision"]:
                continue
            url = f"https://huggingface.co/{cfg['repo']}/resolve/{cfg['revision']}/{file}"
            tmp = path.with_suffix(path.suffix + ".part")
            with session.get(url, stream=True, timeout=(15, 120)) as res:
                res.raise_for_status()
                with tmp.open("wb") as stream:
                    for part in res.iter_content(1024 * 1024):
                        stream.write(part)
                if "Content-Length" in res.headers and "Content-Encoding" not in res.headers:
                    assert tmp.stat().st_size == int(res.headers["Content-Length"])
            tmp.replace(path)
            print(name, file, path.stat().st_size, flush=True)
        (dest / "revision").write_text(cfg["revision"])


if __name__ == "__main__":
    main()
