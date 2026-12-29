"""用假的生成程序测试队列、进度、取消、报错和文件访问。不需要 Mac、模型或网络。

运行: python3 -m unittest discover tests
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PORT = 17999
sys.path.insert(0, str(REPO / "app"))
from pose import backend as pose  # noqa: E402

STUB = f"""#!{sys.executable}
import os, sys, time
a = sys.argv; prompt = next(x for x in a if x.startswith('--prompt='))[9:]
lock = os.environ['AISTUDIO_HOME'] + '/lock'
fd = os.open(lock, os.O_CREAT | os.O_EXCL)  # 同时跑两个任务会在这里失败
open(os.environ['AISTUDIO_HOME'] + '/args', 'w').write('\\n'.join(a) + '\\nOFFLINE=' + os.environ.get('HF_HUB_OFFLINE', ''))
def bar(n):
    for i in range(n + 1):
        sys.stderr.write(f'\\r{{100*i//n}}%|##| {{i}}/{{n}} [00:00]'); sys.stderr.flush(); time.sleep(.05)
try:
    if prompt == 'oom': os.kill(os.getpid(), 9) if os.unlink(lock) is None else 0
    if prompt == 'slow': time.sleep(60)
    if 'generate' in a:
        print('[Encoding prompt] ...', file=sys.stderr); bar(8); bar(3); out = a[a.index('-o') + 1]
    else:
        n = int(a[a.index('--steps') + 1])
        if '--image' in a: n -= max(1, int(n * float(a[a.index('--image') + 2])))
        bar(n); out = a[a.index('--output') + 1]
    open(out, 'wb').write(b'0123456789')
finally:
    if os.path.exists(lock): os.unlink(lock)
"""


POSE_STUB = f"""#!{sys.executable}
import json, sys, pathlib
sys.path.insert(0, {str(REPO / 'app/pose')!r})
t = json.load(open(sys.argv[2]))
open(t['root'] + '/pose-task', 'w').write(json.dumps(t))
print('@device mps')
if 'cpu' in t.get('prompt', ''): sys.exit('GPU_NOT_USED')
if pathlib.Path(t['image']).read_bytes() == b'empty': sys.exit('NO_PERSON_FOUND')
print('@node sampler'); print('50%| | 1/2')
for p in t['outputs'].values(): open(p, 'wb').write(b'png')
"""
POSE = {"size": "768x1024"}


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.home = Path(cls.tmp.name)
        for rel in ("photo-env/mflux/bin/mflux-generate-z-image-turbo", "photo-env/mflux/bin/mflux-generate-flux2-edit", "video/.venv/bin/ltx-2-mlx"):
            p = cls.home / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(STUB)
            p.chmod(0o755)
        # 图片缩放需要 Pillow，这里用替身，只验证参数怎么传
        py = cls.home / "photo-env/mflux/bin/python"
        py.write_text('#!/bin/sh\necho "$2" > "$AISTUDIO_HOME/prepare-src"\ncp "$2" "$3" && echo 896x656\n')
        py.chmod(0o755)
        py = cls.home / "pose-env/bin/python"
        py.parent.mkdir(parents=True)
        py.write_text(POSE_STUB)
        py.chmod(0o755)
        (cls.home / "ComfyUI").mkdir()
        (cls.home / "ComfyUI/main.py").touch()
        for b in pose.BACKENDS.values():
            for m in b["models"]:
                d = cls.home / "models" / m["repo"].replace("/", "--")
                d.mkdir(parents=True, exist_ok=True)
                (d / ".aistudio-complete").touch()
        d = cls.home / "models" / pose.OUTPAINT_MODEL["repo"].replace("/", "--")
        d.mkdir(parents=True, exist_ok=True)
        (d / ".aistudio-complete").touch()
        for m in ("mflux-community--flux2-klein-4b-mflux-q4", "filipstrand--Z-Image-Turbo-mflux-4bit", "dgrauet--ltx-2.3-mlx-q4", "mlx-community--gemma-3-12b-it-4bit"):
            (cls.home / "models" / m).mkdir(parents=True)
            (cls.home / "models" / m / ".aistudio-complete").touch()
        env = {**os.environ, "AISTUDIO_HOME": str(cls.home), "AISTUDIO_PORT": str(PORT)}
        cls.proc = subprocess.Popen([sys.executable, str(REPO / "app/server.py")], env=env)
        for _ in range(50):
            try:
                cls.call("/api/health")
                break
            except OSError:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.proc.wait(10)
        cls.tmp.cleanup()

    @staticmethod
    def call(path, data=None, headers=None):
        body = None if data is None else data if isinstance(data, bytes) else json.dumps(data).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", body, headers or {})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=10) as r:
                raw = r.read()
                return r.status, json.loads(raw) if "json" in r.headers["Content-Type"] else raw
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def job(self, job_id):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{PORT}/api/events", timeout=10) as r:
            state = json.loads(r.readline()[6:])
        return next(j for j in state["jobs"] if j["id"] == job_id)

    def wait(self, job_id, *status):
        for _ in range(150):
            j = self.job(job_id)
            if j["status"] in status:
                return j
            time.sleep(0.1)
        self.fail(f"任务停在 {j}")

    def test_queue_runs_one_at_a_time(self):
        ids = [self.call("/api/photo", {"prompt": "--海", "size": "768x768"})[1]["id"]]
        ids.append(self.call("/api/video", {"prompt": "猫", "size": "704x448", "seconds": 2})[1]["id"])
        ids.append(self.call("/api/photo", {"prompt": "山", "size": "512x512", "steps": 4})[1]["id"])
        done = [self.wait(i, "done", "error") for i in ids]
        self.assertEqual([j["status"] for j in done], ["done"] * 3, done)
        self.assertLessEqual(done[0]["ended"], done[1]["started"])
        self.assertLessEqual(done[1]["ended"], done[2]["started"])
        files = {g["file"] for g in self.call("/api/gallery")[1]}
        self.assertTrue({j["file"] for j in done} <= files)

    def test_video_command(self):
        _, up = self.call("/api/upload", b"img", {"X-Filename": "a.png"})
        i = self.call("/api/video", {"prompt": "x", "size": "448x704", "seconds": 1, "image": up["file"], "seed": 7})[1]["id"]
        self.assertEqual(self.wait(i, "done", "error")["status"], "done")
        args = (self.home / "args").read_text().split("\n")
        for flag in ("--low-ram", "--distilled", "--image", "OFFLINE=1"):
            self.assertIn(flag, args)
        self.assertEqual(args[args.index("-f") + 1], "25")

    def test_image_to_image(self):
        _, up = self.call("/api/upload", b"img", {"X-Filename": "a.jpg"})
        base = {"prompt": "换成海边", "image": up["file"]}
        i = self.call("/api/photo", {**base, "mode": "edit"})[1]["id"]
        self.assertEqual(self.wait(i, "done", "error")["status"], "done")
        args = (self.home / "args").read_text().split("\n")
        self.assertTrue(args[0].endswith("flux2-edit"))
        self.assertEqual((args[args.index("--width") + 1], args[args.index("--steps") + 1]), ("896", "4"))
        self.assertIn("--image-paths", args)
        prompt = next(x for x in args if x.startswith("--prompt="))
        self.assertIn("换成海边", prompt)
        self.assertIn("keep the same person, same face, same hairstyle, only change what is described", prompt)
        i = self.call("/api/photo", {**base, "mode": "edit", "shape": "tall"})[1]["id"]
        self.assertEqual(self.wait(i, "done", "error")["size"], "576x1024")
        self.assertEqual(self.call("/api/photo", {**base, "mode": "edit", "shape": "x"})[0], 400)
        i = self.call("/api/photo", {**base, "mode": "redraw", "strength": "small"})[1]["id"]
        job = self.wait(i, "done", "error")
        self.assertEqual((job["status"], job["size"]), ("done", "896x656"))
        args = (self.home / "args").read_text().split("\n")
        self.assertEqual(args[args.index("--image") + 2], "0.6")
        i = self.call("/api/photo", {**base, "mode": "redraw"})[1]["id"]
        self.assertEqual(self.wait(i, "done", "error")["status"], "done")
        args = (self.home / "args").read_text().split("\n")
        self.assertEqual(args[args.index("--image") + 2], "0.6")
        self.assertEqual([p for p in (self.home / "uploads").iterdir() if p.name.startswith(".")], [])
        self.assertEqual(self.call("/api/photo", {"prompt": "a", "mode": "edit"})[0], 400)

    def test_pose(self):
        _, up = self.call("/api/upload", b"photo", {"X-Filename": "me.jpg"})
        i = self.call("/api/skeleton", {"image": up["file"], "backend": "sd15"})[1]["id"]
        skeleton = self.wait(i, "done", "error")["skeleton"]
        i = self.call("/api/pose", {**POSE, "backend": "sd15", "skeleton": skeleton, "extra": "grey hair"})[1]["id"]
        job = self.wait(i, "done", "error")
        self.assertEqual(job["status"], "done", job)
        task = json.loads((self.home / "pose-task").read_text())
        # 出图任务只能拿到骨架图，拿不到参考照片
        self.assertTrue(task["image"].endswith(skeleton + "_sd15.png"))
        self.assertNotIn(Path(up["file"]).name, json.dumps(task))
        self.assertEqual(task["negative"], pose.TEMPLATES["negative"])
        self.assertIn("grey hair", task["prompt"])
        self.assertEqual(list((self.home / "cache").glob("pose-*")), [])
        free = {"backend": "sd15", "skeleton": skeleton, "size": "768x1024", "extra": "dancing in the rain"}
        i = self.call("/api/pose", free)[1]["id"]
        self.assertEqual(self.wait(i, "done", "error")["title"], "dancing in the rain")
        prompt = json.loads((self.home / "pose-task").read_text())["prompt"]
        self.assertEqual(prompt, "dancing in the rain, adult")
        ok = {**POSE, "backend": "sdxl", "skeleton": skeleton}
        for bad in ({"skeleton": up["file"]}, {"extra": "Naked"}, {"extra": "without clothes"}, {"extra": "a teenager"}, {"extra": "短发"}, {"backend": "x"}, {"strength": "nan"}):
            self.assertEqual(self.call("/api/pose", {**ok, **bad})[0], 400, bad)
        i = self.call("/api/pose", {**ok, "extra": "cpu"})[1]["id"]
        self.assertIn("GPU", self.wait(i, "error")["error"])
        _, up = self.call("/api/upload", b"empty", {"X-Filename": "wall.png"})
        i = self.call("/api/skeleton", {"image": up["file"], "backend": "sdxl"})[1]["id"]
        self.assertIn("没有在图里找到人", self.wait(i, "error")["error"])

    def test_pose_workflows(self):
        """出图工作流只有一个图片入口（骨架），骨架工作流关闭脸部识别。"""
        flows = {n: json.loads((REPO / f"app/pose/workflows/{n}.json").read_text()) for n in ("skeleton", "sdxl", "sd15")}
        for name in pose.BACKENDS:
            loads = [k for k, v in flows[name].items() if v["class_type"] == "LoadImage"]
            self.assertEqual(loads, ["skeleton"])
            self.assertEqual(flows[name]["sampler"]["inputs"]["denoise"], 1.0)
            files = [m["files"][0] for m in pose.BACKENDS[name]["models"][:2]]
            used = [flows[name]["model"]["inputs"]["ckpt_name"], flows[name]["controlnet"]["inputs"]["control_net_name"]]
            self.assertEqual(files, used)
        self.assertTrue(all(flows["skeleton"][k]["inputs"]["detect_face"] == "disable" for k in ("thin", "thick")))

    def test_cancel_and_oom(self):
        slow = self.call("/api/photo", {"prompt": "slow", "size": "768x768"})[1]["id"]
        waiting = self.call("/api/photo", {"prompt": "b", "size": "768x768"})[1]["id"]
        self.wait(slow, "running")
        self.call("/api/cancel", {"id": waiting})
        time.sleep(0.5)
        self.call("/api/cancel", {"id": slow})
        self.wait(slow, "cancelled")
        self.wait(waiting, "cancelled")
        (self.home / "lock").unlink(missing_ok=True)
        oom = self.call("/api/video", {"prompt": "oom", "size": "704x448"})[1]["id"]
        self.assertIn("内存不够", self.wait(oom, "error")["error"])

    def test_clear_jobs(self):
        done_id = self.call("/api/photo", {"prompt": "海", "size": "512x512", "steps": 2})[1]["id"]
        done = self.wait(done_id, "done", "error")
        self.assertEqual(done["status"], "done", done)
        out = self.home / done["file"]
        self.assertTrue(out.exists())
        err_id = self.call("/api/video", {"prompt": "oom", "size": "704x448"})[1]["id"]
        self.assertEqual(self.wait(err_id, "error")["status"], "error")
        (self.home / "lock").unlink(missing_ok=True)
        slow = self.call("/api/photo", {"prompt": "slow", "size": "768x768"})[1]["id"]
        cancelled = self.call("/api/photo", {"prompt": "queued-clear", "size": "768x768"})[1]["id"]
        waiting = self.call("/api/photo", {"prompt": "wait-clear", "size": "768x768"})[1]["id"]
        self.wait(slow, "running")
        self.call("/api/cancel", {"id": cancelled})
        self.wait(cancelled, "cancelled")
        self.assertEqual(self.job(waiting)["status"], "queued")
        code, body = self.call("/api/clear-jobs", {})
        self.assertEqual(code, 200)
        self.assertGreaterEqual(body["count"], 3)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{PORT}/api/events", timeout=10) as r:
            jobs = {j["id"]: j for j in json.loads(r.readline()[6:])["jobs"]}
        self.assertNotIn(done_id, jobs)
        self.assertNotIn(err_id, jobs)
        self.assertNotIn(cancelled, jobs)
        self.assertEqual(jobs[slow]["status"], "running")
        self.assertEqual(jobs[waiting]["status"], "queued")
        self.assertTrue(out.exists())
        self.assertTrue((self.home / done["file"]).with_suffix(".json").exists())
        self.call("/api/cancel", {"id": waiting})
        self.call("/api/cancel", {"id": slow})
        self.wait(slow, "cancelled")
        self.wait(waiting, "cancelled")
        (self.home / "lock").unlink(missing_ok=True)
        self.assertEqual(self.call("/api/clear-jobs", {}, {"Host": "evil.com"})[0], 403)
        self.assertEqual(self.call("/api/clear-jobs", {})[0], 200)

    def test_delete(self):
        up = self.call("/api/upload", b"img", {"X-Filename": "a.jpg"})[1]["file"]
        base = {"prompt": "换成海边", "image": up, "mode": "edit"}
        files = [self.wait(self.call("/api/photo", {**base, "seed": s})[1]["id"], "done", "error")["file"] for s in (1, 2)]
        for bad in ("../server.pid", up, "outputs/none.png", None):
            self.assertEqual(self.call("/api/delete", {"file": bad})[0], 400, bad)
        self.assertEqual(self.call("/api/delete", {"file": files[0]})[0], 200)
        self.assertFalse((self.home / files[0]).exists() or (self.home / files[0]).with_suffix(".json").exists())
        self.assertTrue((self.home / up).exists())  # 另一个作品还在用
        self.assertEqual(self.call("/api/delete", {"file": files[1]})[0], 200)
        self.assertFalse((self.home / up).exists())
        up = self.call("/api/upload", b"img", {"X-Filename": "a.jpg"})[1]["file"]
        self.assertGreaterEqual(self.call("/api/clear-uploads", {})[1]["count"], 1)
        self.assertFalse((self.home / up).exists())

    def test_no_nudity(self):
        self.assertTrue(hasattr(pose, "NUDE"))
        up = self.call("/api/upload", b"img", {"X-Filename": "a.jpg"})[1]["file"]
        for p in ("帮我改成她没有穿衣服的样子", "脱掉她的衣服", "全裸", "make her naked", "remove her clothes", "undress"):
            self.assertEqual(self.call("/api/photo", {"prompt": p, "size": "768x768"})[0], 400, p)
            self.assertEqual(self.call("/api/video", {"prompt": p, "size": "704x448"})[0], 400, p)
            self.assertEqual(self.call("/api/photo", {"prompt": p, "mode": "edit", "image": up})[0], 400, p)
            self.assertEqual(self.call("/api/photo", {"prompt": p, "mode": "redraw", "image": up})[0], 400, p)
        for p in ("把衣服换成红色", "穿着衬衫的人在海边", "a person wearing winter clothes", "脱下帽子", "裸眼3D广告牌", "清晨的山谷，薄雾，写实风景"):
            self.assertIsNone(pose.NUDE.search(p), p)
        i = self.call("/api/photo", {"prompt": "清晨的山谷，薄雾，写实风景", "size": "768x768"})[1]["id"]
        self.assertEqual(self.wait(i, "done", "error")["status"], "done")
        self.assertTrue(pose.NUDE.search("remove her clothes"))
        self.assertTrue(pose.NUDE.search("脱掉她的衣服"))

    def test_edit_uses_original_source(self):
        up = self.call("/api/upload", b"img", {"X-Filename": "face.jpg"})[1]["file"]
        first = self.wait(self.call("/api/photo", {"prompt": "换成海边", "image": up, "mode": "edit", "seed": 11})[1]["id"], "done", "error")
        self.assertEqual(first["status"], "done", first)
        item = next(g for g in self.call("/api/gallery")[1] if g["file"] == first["file"])
        self.assertEqual(item["origin"], up)
        second = self.wait(self.call("/api/photo", {"prompt": "换成公园", "image": first["file"], "mode": "edit", "seed": 12})[1]["id"], "done", "error")
        self.assertEqual(second["status"], "done", second)
        self.assertEqual((self.home / "prepare-src").read_text().strip(), str(self.home / up))
        again = next(g for g in self.call("/api/gallery")[1] if g["file"] == second["file"])
        self.assertEqual(again["origin"], up)
        text = self.wait(self.call("/api/photo", {"prompt": "山", "size": "512x512", "seed": 13})[1]["id"], "done", "error")
        edited = self.wait(self.call("/api/photo", {"prompt": "加一顶帽子", "image": text["file"], "mode": "edit", "seed": 14})[1]["id"], "done", "error")
        self.assertEqual(edited["status"], "done", edited)
        derived = next(g for g in self.call("/api/gallery")[1] if g["file"] == edited["file"])
        self.assertEqual(derived["origin"], text["file"])
        third = self.wait(self.call("/api/photo", {"prompt": "换成夜景", "image": edited["file"], "mode": "edit", "seed": 15})[1]["id"], "done", "error")
        self.assertEqual(third["status"], "done", third)
        self.assertEqual((self.home / "prepare-src").read_text().strip(), str(self.home / text["file"]))

    def test_outpaint(self):
        self.assertEqual(self.call("/api/outpaint", {})[0], 400)
        self.assertEqual(self.call("/api/outpaint", {"image": "outputs/none.png"})[0], 400)
        _, up = self.call("/api/upload", b"img", {"X-Filename": "half.jpg"})
        self.assertEqual(self.call("/api/outpaint", {"image": up["file"], "prompt": "remove her clothes"})[0], 400)
        self.assertEqual(self.call("/api/outpaint", {"image": up["file"], "prompt": "脱掉她的衣服"})[0], 400)
        self.assertEqual(self.call("/api/outpaint", {"image": up["file"], "prompt": "短发"})[0], 400)
        i = self.call("/api/outpaint", {"image": up["file"], "prompt": "blue jeans"})[1]["id"]
        job = self.wait(i, "done", "error")
        self.assertEqual(job["status"], "done", job)
        task = json.loads((self.home / "pose-task").read_text())
        self.assertEqual(task["workflow"], "outpaint")
        self.assertIn("full body, standing, legs and feet visible, wearing shoes, clothed", task["prompt"])
        self.assertIn("blue jeans", task["prompt"])
        self.assertIn("cropped", task["negative"])
        self.assertIn("nude", task["negative"])
        item = next(g for g in self.call("/api/gallery")[1] if g["file"] == job["file"])
        self.assertEqual(item["mode"], "outpaint")
        self.assertEqual(item["source"], Path(up["file"]).name)
        i = self.call("/api/outpaint", {"image": job["file"]})[1]["id"]
        job2 = self.wait(i, "done", "error")
        self.assertEqual(job2["status"], "done", job2)
        item2 = next(g for g in self.call("/api/gallery")[1] if g["file"] == job2["file"])
        self.assertEqual(item2["source"], job["file"])

    def test_rejects_bad_input(self):
        for path, d in [
            ("/api/photo", {"prompt": " ", "size": "768x768"}),
            ("/api/photo", {"prompt": "a", "size": "9999x9999"}),
            ("/api/photo", {"prompt": "a", "size": "768x768", "steps": "abc"}),
            ("/api/video", {"prompt": "a", "size": "704x448", "image": "../../etc/passwd"}),
            ("/api/download", {"group": "photo"}),
        ]:
            self.assertEqual(self.call(path, d)[0], 400, path)
        self.assertEqual(self.call("/files/outputs/../server.pid")[0], 404)
        self.assertEqual(self.call("/api/health", headers={"Host": "evil.com"})[0], 403)
        self.assertEqual(self.call("/api/quit", {}, {"Origin": "https://evil.com"})[0], 403)

    def test_range(self):
        (self.home / "outputs/r.mp4").write_bytes(b"0123456789")
        self.assertEqual(self.call("/files/outputs/r.mp4", headers={"Range": "bytes=2-4"}), (206, b"234"))
        self.assertEqual(self.call("/files/outputs/r.mp4", headers={"Range": "bytes=-3"}), (206, b"789"))


if __name__ == "__main__":
    unittest.main()
