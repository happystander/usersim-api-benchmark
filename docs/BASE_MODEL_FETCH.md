# 固定基模下载与兼容config

HF交接模型包只含LoRA及optimizer/RNG恢复状态，不含原始2B权重。原服务器已有基模，不需要重复下载。新机器可在独立恢复目录中下载精确版本，然后核对manifest的19文件。下面不写原绝对路径，不启动模型：

```python
import hashlib, json, shutil
from pathlib import Path
from huggingface_hub import snapshot_download
m = json.loads(Path("training/ASSET_MANIFEST.json").read_text())
b = m["base_model"]
root = Path("/data3/lyq/usersim_handoff_assets").resolve()
dst = root / "legacy-layout" / b["legacy_directory"].lstrip("/")
snapshot_download(b["repo_id"], revision=b["revision"],
                  allow_patterns=[f["path"] for f in b["files"]], local_dir=dst)
for f in b["files"]:
    p = dst / f["path"]
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    assert p.stat().st_size == f["size_bytes"] and h.hexdigest() == f["sha256"], p
a = b["legacy_config_alias"]
alias = root / "legacy-layout" / a["path"].lstrip("/")
alias.parent.mkdir(parents=True, exist_ok=True)
source = dst / a["source_model_file"]
assert hashlib.sha256(source.read_bytes()).hexdigest() == a["sha256"]
if alias.exists():
    assert alias.read_bytes() == source.read_bytes()
else:
    shutil.copyfile(source, alias)
```

这些路径仍在独立output目录下；如何对接原科学源码的绝对路径，请按TRAINING_HANDOFF的原机器／新机器流程操作。不要把密封checkpoint里的路径字符串直接替换后仍声称原身份未变。
