"""AI Studio 本地服务。只用 Python 标准库，只监听 127.0.0.1。

所有任务（下载、照片、视频）排在同一个队列里，由一个线程逐个执行；
每个任务是独立进程，进程结束时系统会收回它占用的全部内存。
"""
import json
import mimetypes
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from pose import backend as pose

ROOT = Path(os.environ.get("AISTUDIO_HOME", Path.home() / "AIStudio"))
PORT = int(os.environ.get("AISTUDIO_PORT", "17861"))
IDLE_EXIT = float(os.environ.get("AISTUDIO_IDLE_EXIT", "180"))
APP = Path(__file__).resolve().parent
OUT, UPLOADS, MODELS, LOGS = ROOT / "outputs", ROOT / "uploads", ROOT / "models", ROOT / "logs"
PHOTO_PY = ROOT / "photo-env/mflux/bin/python"
PHOTO_BIN = ROOT / "photo-env/mflux/bin/mflux-generate-z-image-turbo"
EDIT_BIN = ROOT / "photo-env/mflux/bin/mflux-generate-flux2-edit"
VIDEO_BIN = ROOT / "video/.venv/bin/ltx-2-mlx"
GB = 10**9
COMFY = ROOT / "ComfyUI/main.py"  # 安装脚本最后才放好它，所以存在就代表装完整了
BINS = {"photo": PHOTO_BIN, "edit": EDIT_BIN, "video": VIDEO_BIN, "pose_sdxl": COMFY, "pose_sd15": COMFY, "outpaint": COMFY}
SPARE = 10 * GB  # 下载后至少留这么多空间，给系统和虚拟内存用

GROUPS = {
    "photo": [
        {
            "repo": "filipstrand/Z-Image-Turbo-mflux-4bit",
            "name": "Z-Image Turbo（4-bit）",
            "base": "Tongyi-MAI/Z-Image-Turbo",
        }
    ],
    "edit": [
        {
            "repo": "mflux-community/flux2-klein-4b-mflux-q4",
            "name": "FLUX.2 Klein 4B（4-bit，用来改图）",
            "base": "black-forest-labs/FLUX.2-klein-4B",
        }
    ],
    "video": [
        {"repo": "dgrauet/ltx-2.3-mlx-q4", "name": "LTX-2.3（int4）", "base": "Lightricks/LTX-2.3"},
        {
            "repo": "mlx-community/gemma-3-12b-it-4bit",
            "name": "Gemma 3 12B（4-bit，视频模型用来理解提示词）",
            "base": "google/gemma-3-12b-it",
        },
    ],
}
GROUPS |= {f"pose_{name}": b["models"] for name, b in pose.BACKENDS.items()}
GROUPS["outpaint"] = [pose.OUTPAINT_MODEL]
POSE_SIZES = {(768, 1024), (832, 1216), (1024, 768), (1216, 832), (1024, 1024)}
PHOTO_SIZES = {(512, 512), (768, 768), (1024, 1024), (768, 1024), (1024, 768), (720, 1280), (1280, 720)}
IMAGE_SIDES = {768, 1024}  # 图生图保持原图比例，这里只选大小
# 改动程度 → mflux 的参考强度（越大越像原图）
STRENGTHS = {"small": 0.6, "medium": 0.4, "large": 0.2}
# 改图时追加，尽量保住原图里的人和脸
EDIT_KEEP = "keep the same person, same face, same hairstyle, only change what is described"
# 改图时可以换画面形状，例如从头像画出全身：形状 → 边长 → 宽高
SHAPES = {"tall": {768: (576, 1024), 1024: (768, 1360)}, "wide": {768: (1024, 576), 1024: (1360, 768)}}
EDIT_STEPS = 4  # FLUX.2 Klein 蒸馏版固定 4 步
# 两阶段流程会把宽高对齐到 64 的倍数，所以“480p”实际是 704x448。
VIDEO_SIZES = {(704, 448), (448, 704), (512, 512)}
VIDEO_FRAMES = {1: 25, 2: 49, 3: 73, 4: 97, 5: 121}  # 必须是 8k+1


class UserError(Exception):
    """可以直接给用户看的中文错误。"""


def model_dir(repo):
    return MODELS / repo.replace("/", "--")


def ready(group):
    return all((model_dir(m["repo"]) / ".aistudio-complete").exists() for m in GROUPS[group])


def dir_bytes(path):
    total = 0
    for base, _, files in os.walk(path):
        for f in files:
            try:
                total += os.stat(os.path.join(base, f)).st_blocks * 512
            except OSError:
                pass
    return total


def explain(kind, code, log):
    """把日志翻译成用户能看懂的原因。"""
    if "GPU_NOT_USED" in log:
        return "没有检测到 GPU，已停止，免得用 CPU 跑很久。请重启 Mac 再试；还是不行就把详细信息发给我。"
    if "NO_PERSON_FOUND" in log:
        return "没有在图里找到人。请换一张全身清楚、没被挡住的图。"
    low = log.lower()
    has = lambda *words: any(w in low for w in words)  # noqa: E731
    if code in (-9, 137) or has("insufficient memory", "out of memory", "outofmemory", "metal::malloc", "jetsam"):
        tip = "换小一点的尺寸" if kind == "photo" else "改用 SD 1.5（快速）" if kind in ("pose", "skeleton") else "换一张小一点的图" if kind == "outpaint" else "把时长改成 1 秒或换成 512x512"
        return f"内存不够，任务被系统停止了。请关掉浏览器其他标签页和不用的软件，或{tip}，再试一次。"
    if has("no space left"):
        return "硬盘空间不够了。请清理一些空间后再试。"
    if has("gpu timeout", "command buffer execution failed"):
        return "显卡处理超时或出错。请关掉其他占用显卡的软件，换小一点的尺寸再试。"
    if kind == "download":
        if has("401", "403", "gated"):
            return "模型网站拒绝了下载。这个模型可能需要先在 Hugging Face 登录并同意许可证。"
        return "下载中断了，请检查网络。能打开 huggingface.co 才能下载；再点一次会接着下，不用重头来。"
    if has("ffmpeg not found"):
        return "缺少视频编码工具 ffmpeg。请重新运行一次安装命令。"
    if has("battery"):
        return "电池电量太低，任务停止了。请接上电源再试。"
    if has("offline mode", "localentrynotfound", "filenotfounderror", "no such file"):
        return "有文件缺失，可能是模型没下载完整。请重新运行一次安装命令，仍不行就把下面的详细信息发给我。"
    return "生成失败了。请展开下面的详细信息，复制发给 Claude 查看原因。"


class Studio:
    def __init__(self):
        self.cv = threading.Condition(threading.RLock())
        self.jobs = []
        self.version = 0
        self.clients = 0
        self.last_client = time.time()
        self.proc = None
        self.closing = False
        self.info_cache = {}
        self.device = None

    # ---------- 状态 ----------
    def bump(self):
        with self.cv:
            self.version += 1
            self.cv.notify_all()

    def update(self, job, **kw):
        with self.cv:
            job.update(kw)
            self.bump()

    def busy(self):
        return any(j["status"] in ("queued", "running", "cancelling") for j in self.jobs)

    def state(self):
        with self.cv:
            jobs = [{k: v for k, v in j.items() if not k.startswith("_")} for j in self.jobs[-30:]]
        return {
            "ready": {g: ready(g) for g in GROUPS},
            "installed": {g: b.exists() for g, b in BINS.items()},
            "free": shutil.disk_usage(ROOT).free,
            "device": self.device,
            "jobs": jobs,
        }

    # ---------- 新任务 ----------
    def add(self, kind, title, **kw):
        job = {
            "id": secrets.token_hex(6),
            "kind": kind,
            "title": title,
            "status": "queued",
            "progress": 0,
            "stage": "排队中",
            "created": time.time(),
            **kw,
        }
        with self.cv:
            if self.closing:
                raise UserError("AI Studio 正在退出。")
            self.jobs.append(job)
            self.bump()
        return job["id"]

    def add_photo(self, d):
        prompt = clean_prompt(d)
        if d.get("mode") in ("edit", "redraw"):
            return self.add_from_image(d, prompt)
        size = parse_size(d, PHOTO_SIZES)
        steps = as_int(d.get("steps", 9), "步数", 1, 30)
        self.require("photo")
        return self.add("photo", prompt, _size=size, _steps=steps, _seed=as_seed(d), size="x".join(map(str, size)))

    def add_from_image(self, d, prompt):
        edit = d["mode"] == "edit"
        side = as_int(d.get("side", 768), "大小", 512, 1024)
        if side not in IMAGE_SIDES or d.get("strength", "small") not in STRENGTHS:
            raise UserError("不支持这个选项。")
        shape = d.get("shape", "same") if edit else "same"
        if shape != "same" and shape not in SHAPES:
            raise UserError("不支持这个选项。")
        steps = EDIT_STEPS if edit else as_int(d.get("steps", 9), "步数", 1, 30)
        image = original_image(pick_image(d))
        self.require("edit" if edit else "photo")
        return self.add(
            "photo", prompt, mode=d["mode"], size="", _side=side, _steps=steps, _seed=as_seed(d), _image=image,
            _strength=STRENGTHS[d.get("strength", "small")], _shape=shape,
        )  # fmt: skip

    def add_video(self, d):
        prompt = clean_prompt(d)
        size = parse_size(d, VIDEO_SIZES)
        secs = as_int(d.get("seconds", 2), "时长", 1, 5)
        image = pick_image(d) if d.get("image") else None
        self.require("video")
        return self.add(
            "video", prompt, _size=size, _secs=secs, _seed=as_seed(d), _image=image, size="x".join(map(str, size))
        )

    def add_skeleton(self, d):
        image = pick_image(d)
        self.require(pose_group(d))
        return self.add("skeleton", "提取骨架", _image=image)

    def add_pose(self, d):
        group = pose_group(d)
        skeleton = str(d.get("skeleton", ""))
        # 只接受本 App 提取出来的骨架图，参考照片本身不会进入出图流程
        image = safe_file(f"{skeleton}_{d['backend']}.png") if re.fullmatch(r"uploads/skeleton_[0-9a-f]{12}", skeleton) else None
        if image is None:
            raise UserError("请先选参考图并提取骨架。")
        try:
            title, prompt = pose.compose(d)
        except ValueError as e:
            raise UserError(str(e)) from None
        try:
            strength = float(d.get("strength", 0.85))
        except (TypeError, ValueError):
            strength = -1
        if not 0.3 <= strength <= 1.2:
            raise UserError("姿势强度要在 0.3 到 1.2 之间。")
        size = parse_size(d, POSE_SIZES)
        steps = as_int(d.get("steps", 25), "步数", 10, 40)
        self.require(group)
        task = {
            "backend": d["backend"], "image": str(image), "prompt": prompt, "negative": pose.TEMPLATES["negative"],
            "size": size, "steps": steps, "strength": strength, "seed": as_seed(d),
        }  # fmt: skip
        return self.add("pose", title, size="x".join(map(str, size)), _task=task)

    def add_outpaint(self, d):
        image = pick_image(d)
        if str(d.get("prompt") or d.get("extra") or "").strip():
            clean_prompt({"prompt": d.get("prompt") or d.get("extra")})
        try:
            title, prompt = pose.outpaint_prompt(d)
        except ValueError as e:
            raise UserError(str(e)) from None
        steps = as_int(d.get("steps", 25), "步数", 10, 40)
        self.require("outpaint")
        task = {
            "workflow": "outpaint", "image": str(image), "prompt": prompt, "negative": pose.OUTPAINT_NEGATIVE,
            "steps": steps, "seed": as_seed(d),
        }  # fmt: skip
        return self.add("outpaint", title, size="512x1024", _image=image, _task=task)

    def require(self, group):
        if not BINS[group].exists():
            raise UserError("这项功能还没安装好，请重新运行一次安装命令。")
        if not ready(group):
            raise UserError("请先下载模型。")

    def model_info(self, group):
        """从 Hugging Face 查询实际大小和许可证，不用写死的数字。"""
        if group not in self.info_cache:
            query = json.dumps([{"repo": m["repo"], "files": m.get("files")} for m in GROUPS[group]])
            try:
                r = subprocess.run(
                    [str(PHOTO_PY), str(APP / "hf_worker.py"), "info", query],
                    capture_output=True, text=True, timeout=120, env=child_env(online=True),
                )  # fmt: skip
                items = json.loads(r.stdout.strip().splitlines()[-1])
            except (OSError, subprocess.TimeoutExpired, IndexError, ValueError):
                raise UserError("查不到模型信息。请确认能打开 huggingface.co，然后重试。") from None
            self.info_cache[group] = [{**m, **i} for m, i in zip(GROUPS[group], items)]
        items = [{**i, "done": (model_dir(i["repo"]) / ".aistudio-complete").exists()} for i in self.info_cache[group]]
        left = sum(max(0, i["bytes"] - dir_bytes(model_dir(i["repo"]))) for i in items if not i["done"])
        free = shutil.disk_usage(ROOT).free
        return {"items": items, "remaining": left, "free": free, "spare": SPARE, "enough": free >= left + SPARE}

    def add_download(self, d):
        group = d.get("group")
        if group not in GROUPS:
            raise UserError("未知的模型。")
        if d.get("agree") is not True:
            raise UserError("需要你先同意许可证，才会开始下载。")
        info = self.model_info(group)
        if not info["enough"]:
            raise UserError(
                f"空间不够：还要下载 {info['remaining'] / GB:.1f} GB，并预留 {SPARE // GB} GB，"
                f"现在只剩 {info['free'] / GB:.1f} GB。"
            )
        with self.cv:
            if any(
                j["kind"] == "download" and j["_group"] == group and j["status"] in ("queued", "running", "cancelling")
                for j in self.jobs
            ):
                raise UserError("这个模型已经在下载或排队了。")
            return self.add(
                "download", "下载模型：" + "、".join(i["name"] for i in info["items"]), _group=group, _items=info["items"]
            )

    def cancel(self, job_id):
        with self.cv:
            job = next((j for j in self.jobs if j["id"] == job_id), None)
            if not job:
                raise UserError("找不到这个任务。")
            if job["status"] == "queued":
                self.update(job, status="cancelled", stage="已取消")
            elif job["status"] == "running":
                self.update(job, status="cancelling", stage="正在取消…")
                if self.proc:
                    threading.Thread(target=kill_group, args=(self.proc,), daemon=True).start()

    def clear_finished(self):
        """从任务列表里去掉已完成、失败和已取消的任务，不删作品文件。"""
        with self.cv:
            keep = [j for j in self.jobs if j["status"] not in ("done", "error", "cancelled")]
            removed = len(self.jobs) - len(keep)
            if removed:
                self.jobs = keep
                self.bump()
            return removed

    # ---------- 执行 ----------
    def worker(self):
        while True:
            with self.cv:
                job = next((j for j in self.jobs if j["status"] == "queued"), None)
                while job is None and not self.closing:
                    self.cv.wait()
                    job = next((j for j in self.jobs if j["status"] == "queued"), None)
                if self.closing:
                    return
                self.update(job, status="running", stage="正在启动…", started=time.time())
            try:
                getattr(self, "run_" + job["kind"])(job)
            except UserError as e:
                self.update(job, status="error", error=str(e))
            except Exception as e:  # 单个任务出错不能让队列停下
                self.update(job, status="error", error="程序内部出错了。", detail=repr(e))
            self.update(job, ended=time.time())

    def execute(self, job, cmd, on_text, online=False, cwd=None):
        """运行一个子进程直到结束。返回 True 表示成功；失败和取消会写入 job。"""
        tail = deque(maxlen=60)
        with self.cv:
            if job["status"] == "cancelling" or self.closing:
                self.update(job, status="cancelled", stage="已取消")
                return False
            proc = self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                start_new_session=True, env=child_env(online), cwd=cwd or ROOT,
            )  # fmt: skip
        if shutil.which("caffeinate"):  # 任务期间不让 Mac 自动睡眠
            subprocess.Popen(["caffeinate", "-i", "-w", str(proc.pid)])
        with open(LOGS / f"{job['kind']}.log", "a", encoding="utf-8") as log:
            log.write(f"\n===== {time.strftime('%F %T')} {job['id']} =====\n")
            buf = b""
            while chunk := os.read(proc.stdout.fileno(), 4096):
                # 进度条用 \r 刷新，所以 \r 和 \n 都算一行结束
                *lines, buf = re.split(rb"[\r\n]", buf + chunk)
                for raw in lines:
                    line = raw.decode("utf-8", "replace").strip()
                    if line:
                        tail.append(line)
                        log.write(line + "\n")
                        on_text(line)
            if buf:
                tail.append(buf.decode("utf-8", "replace"))
        code = proc.wait()
        with self.cv:
            self.proc = None
            if job["status"] == "cancelling":
                self.update(job, status="cancelled", stage="已取消")
                return False
            if code != 0:
                text = "\n".join(tail)
                self.update(job, status="error", error=explain(job["kind"], code, text), detail=f"退出代码 {code}\n{text}")
                return False
        return True

    def finish(self, job, path, meta):
        if not path.exists() or path.stat().st_size == 0:
            raise UserError("程序运行完了，但没有生成文件。请查看 ~/AIStudio/logs 里的日志。")
        source = job.get("_image")
        if source:
            origin = original_image(source)
            folder = "uploads" if origin.parent == UPLOADS.resolve() else "outputs"
            meta["origin"] = f"{folder}/{origin.name}"  # 再改这张图时回到最初的原图，避免越改越偏
            if source.parent == UPLOADS.resolve():
                meta["source"] = source.name  # 删除作品时，一起删掉放进来的原图
            elif source.parent == OUT.resolve():
                meta["source"] = "outputs/" + source.name
        path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        self.update(job, status="done", progress=100, stage="完成", file="outputs/" + path.name)

    def run_photo(self, job):
        steps, seed, mode = job["_steps"], job["_seed"], job.get("mode")
        out = OUT / f"photo_{time.strftime('%Y%m%d_%H%M%S')}_{seed}.png"
        self.update(job, stage="正在载入模型…", progress=3)
        tmp = UPLOADS / f".{job['id']}.png"
        try:
            total = steps
            if mode:
                w, h = self.prepare_image(job, tmp)
            else:
                w, h = job["_size"]
            if mode == "edit":
                cmd = [EDIT_BIN, "--model", model_dir(GROUPS["edit"][0]["repo"]), "--image-paths", tmp]
            else:
                cmd = [PHOTO_BIN, "--model", model_dir(GROUPS["photo"][0]["repo"])]
            if mode == "redraw":
                cmd += ["--image", tmp, job["_strength"]]
                total = steps - max(1, int(steps * job["_strength"]))  # 图生图会跳过前几步
                if total < 1:
                    raise UserError("步数太少了，请至少填 2 步。")
            prompt = f"{job['title']}, {EDIT_KEEP}" if mode == "edit" else job["title"]
            cmd += [
                f"--prompt={prompt}", "--width", w, "--height", h, "--steps", steps, "--seed", seed,
                "--low-ram", "--output", out,
            ]  # fmt: skip

            def on_text(line):
                m = re.search(r"(\d+)/(\d+)", line)
                if "%|" in line and m and int(m[2]) == total:
                    n = int(m[1])
                    stage = "正在解码并保存…" if n == total else f"正在生成：第 {n}/{total} 步"
                    self.update(job, stage=stage, progress=10 + 82 * n // total)

            if self.execute(job, list(map(str, cmd)), on_text):
                meta = {"prompt": job["title"], "size": job["size"], "steps": steps, "seed": seed}
                self.finish(job, out, meta | ({"mode": mode} if mode else {}))
        finally:
            tmp.unlink(missing_ok=True)

    def prepare_image(self, job, dst):
        cmd = [PHOTO_PY, APP / "prepare_image.py", job["_image"], dst, job["_side"]]
        r = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, timeout=120, env=child_env())
        if r.returncode:
            raise UserError("这张图片打不开，可能已损坏。请换一张 JPG 或 PNG 试试。")
        size = r.stdout.strip().splitlines()[-1]
        w, h = map(int, size.split("x"))
        if job["_shape"] != "same":  # 参考图保持原样，只改输出画面的形状
            w, h = SHAPES[job["_shape"]][job["_side"]]
        self.update(job, size=f"{w}x{h}")
        return w, h

    def run_comfy(self, job, task, on_text):
        """在独立进程里启动 ComfyUI 跑一个任务，跑完就关掉。"""
        (ROOT / "cache").mkdir(exist_ok=True)
        work = tempfile.mkdtemp(prefix="pose-", dir=ROOT / "cache")

        def on_line(line):
            if line.startswith("@device "):
                self.device = line.split()[1]
                self.update(job, stage="GPU 已就绪，正在载入模型…", progress=8)
            else:
                on_text(line)

        try:
            self.update(job, stage="正在启动 ComfyUI…", progress=2)
            return self.execute(job, pose.command(ROOT, work, task), on_line)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def run_skeleton(self, job):
        base = UPLOADS / f"skeleton_{job['id']}"
        outputs = {f"save_{b}": f"{base}_{b}.png" for b in pose.BACKENDS}

        def on_text(line):
            if line.startswith("@node"):
                self.update(job, stage="正在提取骨架…", progress=min(90, job["progress"] + 20))

        if self.run_comfy(job, {"image": str(job["_image"]), "outputs": outputs}, on_text):
            self.update(job, status="done", progress=100, stage="完成", skeleton="uploads/" + base.name)

    def run_pose(self, job):
        task = job["_task"]
        out = OUT / f"pose_{time.strftime('%Y%m%d_%H%M%S')}_{task['seed']}.png"
        two = task["backend"] == "sd15"
        spans = {"sampler": (15, 50 if two else 92, "正在作画"), "refine": (52, 92, "正在放大细化")}
        node = None

        def on_text(line):
            nonlocal node
            m = re.search(r"%\|.*?(\d+)/(\d+)", line)
            if line.startswith("@node "):
                node = line[6:]
                if node == "decode":
                    self.update(job, stage="正在解码并保存…", progress=94)
            elif m and node in spans:
                lo, hi, label = spans[node]
                n, total = int(m[1]), int(m[2])
                self.update(job, stage=f"{label}：第 {n}/{total} 步", progress=lo + (hi - lo) * n // total)

        if self.run_comfy(job, {**task, "outputs": {"save": str(out)}}, on_text):
            meta = {"prompt": job["title"], "text": task["prompt"], "size": job["size"], "steps": task["steps"]}
            self.finish(job, out, {**meta, "seed": task["seed"], "mode": "pose", "backend": task["backend"]})

    def run_outpaint(self, job):
        task = job["_task"]
        out = OUT / f"outpaint_{time.strftime('%Y%m%d_%H%M%S')}_{task['seed']}.png"
        node = None

        def on_text(line):
            nonlocal node
            m = re.search(r"%\|.*?(\d+)/(\d+)", line)
            if line.startswith("@node "):
                node = line[6:]
                if node == "decode":
                    self.update(job, stage="正在解码并保存…", progress=94)
            elif m and node == "sampler":
                n, total = int(m[1]), int(m[2])
                self.update(job, stage=f"正在补画全身：第 {n}/{total} 步", progress=15 + 77 * n // total)

        if self.run_comfy(job, {**task, "outputs": {"save": str(out)}}, on_text):
            size = job.get("size") or "512x1024"
            try:
                from struct import unpack
                with open(out, "rb") as f:
                    if f.read(8) == b"\x89PNG\r\n\x1a\n":
                        f.seek(16)
                        w, h = unpack(">II", f.read(8))
                        size = f"{w}x{h}"
            except (OSError, ValueError):
                pass
            meta = {"prompt": job["title"], "text": task["prompt"], "size": size, "steps": task["steps"]}
            self.finish(job, out, {**meta, "seed": task["seed"], "mode": "outpaint"})
            self.update(job, size=size)

    def run_video(self, job):
        (w, h), secs, seed, image = job["_size"], job["_secs"], job["_seed"], job["_image"]
        out = OUT / f"video_{time.strftime('%Y%m%d_%H%M%S')}_{seed}.mp4"
        self.update(job, stage="正在启动…", progress=1)
        # 蒸馏流程固定两段：半分辨率 8 步，放大后 3 步
        spans = {8: (12, 45, "第一阶段：生成画面"), 3: (50, 88, "第二阶段：提高清晰度")}
        phases = [
            ("[Loading text encoder", 3, "正在载入文字理解模型…"),
            ("[Encoding prompt", 6, "正在理解提示词…"),
            ("[Loading transformer", 10, "正在载入视频模型…"),
            ("[Loading decoders", 90, "正在解码画面和声音…"),
        ]

        def on_text(line):
            m = re.search(r"(\d+)/(\d+)", line)
            if "%|" in line and m and int(m[2]) in spans:
                lo, hi, label = spans[int(m[2])]
                n, total = int(m[1]), int(m[2])
                p, stage = lo + (hi - lo) * n // total, f"{label}（{n}/{total} 步）"
            else:
                hit = next((x for x in phases if line.startswith(x[0]) and "done in" not in line), None)
                if not hit:
                    return
                p, stage = hit[1], hit[2]
            self.update(job, stage=stage, progress=max(job["progress"], p))

        ltx, gemma = (model_dir(m["repo"]) for m in GROUPS["video"])
        cmd = [
            VIDEO_BIN, "generate", "--distilled", "--low-ram", "--model", ltx, "--gemma", gemma,
            f"--prompt={job['title']}", "-W", w, "-H", h, "-f", VIDEO_FRAMES[secs], "--frame-rate", 24,
            "--seed", seed, "-o", out,
        ]  # fmt: skip
        if image:
            cmd += ["--image", image]
        if self.execute(job, list(map(str, cmd)), on_text):
            meta = {"prompt": job["title"], "size": job["size"], "seconds": secs, "seed": seed}
            self.finish(job, out, {**meta, "from_image": bool(image)})

    def run_download(self, job):
        total = sum(i["bytes"] for i in job["_items"]) or 1
        stop = threading.Event()

        def watch():
            while not stop.wait(2):
                got = min(total, sum(dir_bytes(model_dir(i["repo"])) for i in job["_items"]))
                if job["status"] == "running":
                    self.update(job, progress=min(99, 100 * got // total), stage=f"已下载 {got / GB:.1f} / {total / GB:.1f} GB")

        threading.Thread(target=watch, daemon=True).start()
        try:
            for i in job["_items"]:
                target = model_dir(i["repo"])
                if (target / ".aistudio-complete").exists():
                    continue
                cmd = [str(PHOTO_PY), str(APP / "hf_worker.py"), "download", i["repo"], str(target), *i.get("files", [])]
                if not self.execute(job, cmd, lambda _: None, online=True):
                    return
                (target / ".aistudio-complete").touch()
        finally:
            stop.set()
        self.update(job, status="done", progress=100, stage="模型已就绪")

    # ---------- 退出 ----------
    def shutdown(self):
        with self.cv:
            if self.closing:
                return
            self.closing = True
            proc = self.proc
            self.cv.notify_all()
        if proc:
            kill_group(proc, wait=4)
        (ROOT / "server.pid").unlink(missing_ok=True)
        os._exit(0)

    def idle_watch(self):
        """网页关掉一段时间、又没有任务时，自动退出。"""
        while True:
            time.sleep(min(5, IDLE_EXIT))
            with self.cv:
                idle = not self.clients and not self.busy() and time.time() - self.last_client > IDLE_EXIT
            if idle:
                self.shutdown()


def kill_group(proc, wait=8):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(wait)
            return
        except subprocess.TimeoutExpired:
            pass


def child_env(online=False):
    env = {**os.environ, "PATH": f"{ROOT / 'bin'}:/usr/bin:/bin:/usr/sbin:/sbin", "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    env |= {"HF_HOME": str(ROOT / "cache/huggingface"), "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1"}
    if not online:  # 生成时完全离线
        env |= {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    return env


def clean_prompt(d):
    p = " ".join(str(d.get("prompt", "")).split())
    if not p:
        raise UserError("请先写提示词。")
    if len(p) > 2000:
        raise UserError("提示词太长了，请控制在 2000 字以内。")
    if pose.NUDE.search(p):
        raise UserError("AI Studio 不生成裸露内容，也不会把照片里的人改成没穿衣服。请改一下描述。")
    return p


def as_int(v, name, lo, hi):
    try:
        n = int(v)
    except (TypeError, ValueError):
        raise UserError(f"{name}要填数字。") from None
    if not lo <= n <= hi:
        raise UserError(f"{name}要在 {lo} 到 {hi} 之间。")
    return n


def as_seed(d):
    return secrets.randbelow(2**31) if d.get("seed") in (None, "") else as_int(d["seed"], "随机种子", 0, 2**31 - 1)


def parse_size(d, allowed):
    try:
        size = tuple(int(x) for x in str(d.get("size")).split("x"))
    except ValueError:
        size = None
    if size not in allowed:
        raise UserError("不支持这个尺寸。")
    return size


def safe_file(rel):
    """只允许访问 outputs 和 uploads 里的文件。"""
    p = (ROOT / str(rel)).resolve()
    ok = p.parent in (OUT.resolve(), UPLOADS.resolve()) and p.is_file() and not p.name.startswith(".")
    return p if ok else None


def pose_group(d):
    if d.get("backend") not in pose.BACKENDS:
        raise UserError("不支持这个模型。")
    return "pose_" + d["backend"]


def pick_image(d):
    image = safe_file(d["image"]) if d.get("image") else None
    if image is None or image.suffix == ".mp4":
        raise UserError("请先选择一张图片。")
    return image


def original_image(path):
    """作品如果是从另一张图改出来的，回到最初那张，避免反复改图后人脸越来越不像。"""
    if path.parent != OUT.resolve():
        return path
    try:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return path
    src = meta.get("source")
    origin = meta.get("origin") or (src if src and "/" in str(src) else f"uploads/{src}" if src else None)
    found = safe_file(origin) if origin else None
    return found if found and found.suffix != ".mp4" else path


def gallery():
    items = []
    for p in OUT.iterdir():
        if p.suffix in (".png", ".mp4"):
            try:
                meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue  # 没有说明文件 = 取消或失败留下的半成品
            items.append({"file": "outputs/" + p.name, "time": p.stat().st_mtime, **meta})
    return sorted(items, key=lambda i: -i["time"])[:200]


def delete_output(rel):
    """永久删除一个作品，以及不再被其他作品用到的原图。"""
    f = safe_file(rel)
    if not f or f.parent != OUT.resolve():
        raise UserError("找不到这个文件。")
    if S.busy():
        raise UserError("正在处理任务，请等它完成或取消后再删除。")
    source = next((i.get("source") for i in gallery() if i["file"] == "outputs/" + f.name), None)
    f.unlink()
    f.with_suffix(".json").unlink(missing_ok=True)
    original = safe_file("uploads/" + source) if source else None
    if original and all(i.get("source") != source for i in gallery()):
        original.unlink()


def clear_uploads():
    """永久删除所有放进来的照片和提取出的骨架，不动作品。"""
    if S.busy():
        raise UserError("正在处理任务，请等它完成或取消后再删除。")
    files = [p for p in UPLOADS.iterdir() if p.is_file()]
    for p in files:
        p.unlink()
    return len(files)


def save_upload(body, name):
    ext = Path(name).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif"):
        raise UserError("只支持 PNG、JPG、WebP 和 HEIC 图片。")
    path = UPLOADS / f"{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}{ext}"
    path.write_bytes(body)
    if ext in (".heic", ".heif"):  # iPhone 照片用系统自带的 sips 转成 JPG
        jpg = path.with_suffix(".jpg")
        try:
            subprocess.run(["sips", "-s", "format", "jpeg", str(path), "--out", str(jpg)], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            raise UserError("这张 HEIC 图片打不开，请先转成 JPG。") from None
        path = jpg
    return "uploads/" + path.name


S = Studio()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def guard(self):
        """挡住其他网页对本机服务的请求（跨站请求与 DNS 重绑定）。"""
        hosts = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in hosts and (origin is None or urlparse(origin).netloc in hosts):
            return True
        self.close_connection = True
        self.reply({"error": "拒绝访问"}, 403)
        return False

    def reply(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, cache="no-store"):
        size, start, end, code = path.stat().st_size, 0, None, 200
        end = size - 1
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m[1] or m[2]) and size:  # Safari 播放视频必须支持 Range
            if m[1]:
                start, end = int(m[1]), min(int(m[2]) if m[2] else end, end)
            else:
                start = max(0, size - int(m[2]))
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            code = 206
        self.send_response(code)
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text/") else ""))
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", cache)
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0 and (chunk := f.read(min(left, 1 << 18))):
                self.wfile.write(chunk)
                left -= len(chunk)

    def events(self):
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with S.cv:
            S.clients += 1
        seen = -1
        try:
            while True:
                with S.cv:
                    changed = S.cv.wait_for(lambda: S.version != seen, timeout=10)
                    seen = S.version
                msg = f"data: {json.dumps(S.state(), ensure_ascii=False)}\n\n" if changed else ": ping\n\n"
                self.wfile.write(msg.encode())
                self.wfile.flush()
                time.sleep(0.2)
        finally:
            with S.cv:
                S.clients -= 1
                S.last_client = time.time()

    def do_GET(self):
        if not self.guard():
            return
        path = unquote(urlparse(self.path).path)
        try:
            if path == "/":
                self.send_file(APP / "index.html")
            elif path == "/api/health":
                self.reply({"app": "aistudio", "busy": S.busy()})
            elif path == "/api/events":
                self.events()
            elif path == "/api/gallery":
                self.reply(gallery())
            elif path.startswith("/api/models/") and path.rsplit("/", 1)[1] in GROUPS:
                self.reply(S.model_info(path.rsplit("/", 1)[1]))
            elif path.startswith("/files/") and (f := safe_file(path[7:])):
                self.send_file(f, "private, max-age=86400")
            else:
                self.reply({"error": "没有这个页面"}, 404)
        except UserError as e:
            self.reply({"error": str(e)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_POST(self):
        if not self.guard():
            return
        path = urlparse(self.path).path
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 60_000_000:
                self.close_connection = True
                raise UserError("图片太大了，请选 60 MB 以内的。")
            body = self.rfile.read(n)
            if path == "/api/upload":
                return self.reply({"file": save_upload(body, unquote(self.headers.get("X-Filename", "")))})
            try:
                d = json.loads(body or b"{}")
            except ValueError:
                d = None
            if not isinstance(d, dict):
                raise UserError("请求格式不对。")
            if path == "/api/photo":
                self.reply({"id": S.add_photo(d)})
            elif path == "/api/video":
                self.reply({"id": S.add_video(d)})
            elif path == "/api/skeleton":
                self.reply({"id": S.add_skeleton(d)})
            elif path == "/api/pose":
                self.reply({"id": S.add_pose(d)})
            elif path == "/api/outpaint":
                self.reply({"id": S.add_outpaint(d)})
            elif path == "/api/download":
                self.reply({"id": S.add_download(d)})
            elif path == "/api/cancel":
                S.cancel(d.get("id"))
                self.reply({"ok": True})
            elif path == "/api/clear-jobs":
                self.reply({"count": S.clear_finished()})
            elif path == "/api/delete":
                delete_output(d.get("file"))
                self.reply({"ok": True})
            elif path == "/api/clear-uploads":
                self.reply({"count": clear_uploads()})
            elif path == "/api/reveal":
                f = safe_file(d.get("file"))
                if not f:
                    raise UserError("找不到这个文件。")
                subprocess.run(["open", "-R", str(f)], check=False)
                self.reply({"ok": True})
            elif path == "/api/quit":
                self.reply({"ok": True})
                threading.Thread(target=S.shutdown).start()
            else:
                self.reply({"error": "没有这个功能"}, 404)
        except UserError as e:
            self.reply({"error": str(e)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True


def main():
    for p in (OUT, UPLOADS, MODELS, LOGS):
        p.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    (ROOT / "server.pid").write_text(str(os.getpid()))
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: threading.Thread(target=S.shutdown).start())
    for target in (S.worker, S.idle_watch):
        threading.Thread(target=target, daemon=True).start()
    print(f"AI Studio: http://127.0.0.1:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
