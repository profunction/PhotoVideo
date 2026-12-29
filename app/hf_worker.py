"""模型信息查询与下载。由 mflux 的 Python 环境运行（自带 huggingface_hub）。

用法: hf_worker.py info '[{"repo": ..., "files": [...]}, ...]'
      hf_worker.py download REPO 目标文件夹 [文件...]    不写文件就下载整个仓库
"""
import json
import sys

from huggingface_hub import HfApi, snapshot_download


def info(models):
    out = []
    for model in models:
        repo, files = model["repo"], model.get("files")
        m = HfApi().model_info(repo, files_metadata=True, timeout=30)
        card = m.card_data.to_dict() if m.card_data else {}
        lic = card.get("license_name") or card.get("license")
        if not lic:
            lic = next((t.split(":", 1)[1] for t in (m.tags or []) if t.startswith("license:")), None)
        sizes = {f.rfilename: f.size or 0 for f in m.siblings}
        if files and not set(files) <= sizes.keys():
            raise SystemExit(f"{repo} 里找不到 {files}")
        out.append(
            {
                "repo": repo,
                "bytes": sum(sizes[f] for f in files or sizes),
                "license": lic,
                "license_link": card.get("license_link"),
                "gated": bool(m.gated),
            }
        )
    print(json.dumps(out))


if __name__ == "__main__":
    if sys.argv[1] == "info":
        info(json.loads(sys.argv[2]))
    else:
        snapshot_download(sys.argv[2], local_dir=sys.argv[3], allow_patterns=sys.argv[4:] or None)
