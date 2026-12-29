"""启动本机 ComfyUI，跑一个工作流，保存结果，再关掉它。由 pose-env 的 Python 运行。

用法: runner.py 任务.json
每个任务都单独启动和关闭 ComfyUI，结束后内存全部归还给系统。
进度写到标准输出，格式和 tqdm 相同（“40%| | 10/25”），由 server.py 统一解析。
"""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import aiohttp
from PIL import Image

from convert import convert_folder
from outpaint import composite, prepare

HERE = Path(__file__).resolve().parent
OOM = 137


def say(text):
    print(text, flush=True)


def free_port():
    """优先用 8188；如果你自己开着另一个 ComfyUI，就换一个空闲端口。"""
    for port in (8188, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise SystemExit("no free port")


def letterbox(src, dst, size):
    """把骨架完整放进目标画面，四周补黑，避免头脚被裁掉。"""
    im = Image.open(src).convert("RGB")
    scale = min(size[0] / im.width, size[1] / im.height)
    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size)
    canvas.paste(im, ((size[0] - im.width) // 2, (size[1] - im.height) // 2))
    canvas.save(dst)


def build(task, uploaded, mask=None):
    g = json.loads((HERE / "workflows" / f"{task['workflow']}.json").read_text(encoding="utf-8"))
    if task["workflow"] == "skeleton":
        g["photo"]["inputs"]["image"] = uploaded
        return g
    if task["workflow"] == "outpaint":
        g["canvas"]["inputs"]["image"] = uploaded
        g["maskimg"]["inputs"]["image"] = mask
        g["positive"]["inputs"]["text"] = task["prompt"]
        g["negative"]["inputs"]["text"] = task["negative"]
        g["sampler"]["inputs"].update(seed=task["seed"], steps=task["steps"])
        return g
    w, h = task["size"]
    g["skeleton"]["inputs"]["image"] = uploaded
    g["positive"]["inputs"]["text"] = task["prompt"]
    g["negative"]["inputs"]["text"] = task["negative"]
    g["pose"]["inputs"]["strength"] = task["strength"]
    for k in ("sampler", "refine"):
        if k in g:
            g[k]["inputs"].update(seed=task["seed"], steps=task["steps"])
    if "upscale" in g:  # SD 1.5 按小图训练：先画 3/4 大小，再放大细化
        g["upscale"]["inputs"].update(width=w, height=h)
        w, h = (round(x * 0.75 / 8) * 8 for x in (w, h))
    g["latent"]["inputs"].update(width=w, height=h)
    return g


async def upload(http, path):
    with open(path, "rb") as f:
        form = aiohttp.FormData()
        form.add_field("image", f, filename="input" + Path(path).suffix)
        async with http.post("/api/upload/image", data=form) as r:
            r.raise_for_status()
            return (await r.json())["name"]


async def run(task, proc, url):
    async with aiohttp.ClientSession(url) as http:
        for _ in range(600):
            if proc.poll() is not None:
                raise SystemExit(OOM if proc.returncode == -9 else 1)
            try:
                async with http.get("/api/system_stats") as r:
                    device = (await r.json())["devices"][0]["type"]
                    break
            except (aiohttp.ClientError, OSError):
                await asyncio.sleep(0.5)
        else:
            raise SystemExit("ComfyUI did not start in time")
        say(f"@device {device}")
        if device != "mps" and not os.environ.get("AISTUDIO_TEST_ALLOW_CPU"):
            raise SystemExit("GPU_NOT_USED")

        uploaded = await upload(http, task["image"])
        mask = await upload(http, task["mask"]) if task.get("mask") else None

        client = uuid.uuid4().hex
        graph = build(task, uploaded, mask)
        async with http.ws_connect(f"/ws?clientId={client}", max_msg_size=0) as ws:
            async with http.post("/api/prompt", json={"prompt": graph, "client_id": client}) as r:
                body = await r.json()
                if r.status != 200 or body.get("node_errors"):
                    raise SystemExit("workflow rejected: " + json.dumps(body, ensure_ascii=False))
                pid = body["prompt_id"]
            await follow(ws, http, proc, pid)
        async with http.get(f"/api/history/{pid}") as r:
            outputs = (await r.json())[pid]["outputs"]
        for node, target in task["outputs"].items():
            image = outputs[node]["images"][0]
            params = {k: image[k] for k in ("filename", "subfolder", "type")}
            async with http.get("/api/view", params=params) as r:
                r.raise_for_status()
                Path(target).write_bytes(await r.read())


async def follow(ws, http, proc, pid):
    """跟踪进度直到完成。ComfyUI 被系统杀掉时连接会断开。"""
    while True:
        try:
            msg = await ws.receive(timeout=10)
        except asyncio.TimeoutError:
            if proc.poll() is not None:
                raise SystemExit(OOM if proc.returncode == -9 else 1) from None
            async with http.get(f"/api/history/{pid}") as r:  # 万一漏了结束消息
                if pid in await r.json():
                    return
            continue
        if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
            await asyncio.sleep(1)
            raise SystemExit(OOM if proc.poll() in (-9, None) else 1)
        if msg.type != aiohttp.WSMsgType.TEXT:
            continue
        event = msg.json()
        kind, data = event.get("type"), event.get("data") or {}
        if data.get("prompt_id") not in (None, pid):
            continue
        if kind == "executing" and data.get("node"):
            say(f"@node {data['node']}")
        elif kind == "progress":
            say(f"{100 * data['value'] // max(1, data['max'])}%| | {data['value']}/{data['max']}")
        elif kind == "execution_error":
            raise SystemExit(f"{data.get('exception_type')}: {data.get('exception_message')}")
        elif kind == "execution_success":
            return


def main():
    task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    root, work = Path(task["root"]), Path(task["work"])
    keep = None
    if task["workflow"] == "outpaint":
        canvas, mask, keep_path = work / "canvas.png", work / "mask.png", work / "keep.png"
        info = prepare(task["image"], canvas, mask, keep_path)
        task["image"], task["mask"], keep = str(canvas), str(mask), (keep_path, info["feather"])
        task["size"] = list(info["canvas"])
    elif task["workflow"] != "skeleton":
        boxed = work / "skeleton.png"
        letterbox(task["image"], boxed, tuple(task["size"]))
        task["image"] = str(boxed)

    # 模型留在 AI Studio 的 models 文件夹，只告诉 ComfyUI 去哪里找（JSON 也是合法的 YAML）
    paths = work / "models.yaml"
    paths.write_text(json.dumps({"aistudio": {"base_path": str(root / "models"), **task["model_dirs"]}}), encoding="utf-8")
    annotators = work / "annotators/lllyasviel"
    annotators.mkdir(parents=True)
    original = root / "models/lllyasviel--Annotators"
    if task["workflow"] == "skeleton":  # 只有提取骨架才用到姿势识别模型
        convert_folder(original, original / "converted")
    if task["workflow"] != "outpaint":
        (annotators / "Annotators").symlink_to(original / "converted")
    for d in ("input", "output", "temp", "user"):
        (work / d).mkdir()

    port = free_port()
    cmd = [
        sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(port), "--offline", "--disable-auto-launch",
        "--disable-metadata", "--disable-all-custom-nodes", "--whitelist-custom-nodes", "comfyui_controlnet_aux",
        "--extra-model-paths-config", str(paths), "--input-directory", str(work / "input"),
        "--output-directory", str(work / "output"), "--temp-directory", str(work / "temp"),
        "--user-directory", str(work / "user"), "--database-url", "sqlite:///:memory:",
        *os.environ.get("AISTUDIO_COMFY_ARGS", "").split(),
    ]  # fmt: skip
    env = {**os.environ, "AUX_ANNOTATOR_CKPTS_PATH": str(work / "annotators"), "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    proc = subprocess.Popen(cmd, cwd=root / "ComfyUI", env=env, stdin=subprocess.DEVNULL)
    try:
        asyncio.run(run(task, proc, f"http://127.0.0.1:{port}"))
    except aiohttp.ClientError:
        time.sleep(1)
        if proc.poll() == -9:
            raise SystemExit(OOM) from None
        raise
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()

    if task["workflow"] == "skeleton" and max(
        hi for _, hi in Image.open(next(iter(task["outputs"].values()))).convert("RGB").getextrema()
    ) < 30:
        raise SystemExit("NO_PERSON_FOUND")
    if keep:
        out = next(iter(task["outputs"].values()))
        composite(out, keep[0], out, keep[1])


if __name__ == "__main__":
    main()
