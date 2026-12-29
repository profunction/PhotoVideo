"""姿势研习的出图后端。

每个后端说明用哪些模型、怎么把一次生成变成一条命令；server.py 只认这个接口。
以后接 mflux：它自带 mflux-generate-z-image-controlnet，支持 --control pose:骨架图:强度，
在 BACKENDS 里加一项，并在 command() 里返回那条命令即可，界面和队列不用改。
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATES = json.loads((HERE / "templates.json").read_text(encoding="utf-8"))

NUDE = re.compile(
    r"\b(nude|nudity|naked|nsfw|topless|nipples|genitals|penis|vagina|boobs|breasts|pussy|dick|cock|sex|porn|erotic|explicit)\b",
    re.I,
)

ANNOTATORS = {
    "repo": "lllyasviel/Annotators",
    "name": "OpenPose 姿势识别",
    "base": "lllyasviel/Annotators",
    "files": ["body_pose_model.pth", "hand_pose_model.pth", "facenet.pth"],
}
BACKENDS = {
    "sdxl": {
        "models": [
            {
                "repo": "stabilityai/stable-diffusion-xl-base-1.0",
                "name": "SDXL 1.0（底模）",
                "base": "stabilityai/stable-diffusion-xl-base-1.0",
                "files": ["sd_xl_base_1.0.safetensors"],
            },
            {
                "repo": "xinsir/controlnet-openpose-sdxl-1.0",
                "name": "OpenPose ControlNet（SDXL）",
                "base": "xinsir/controlnet-openpose-sdxl-1.0",
                "files": ["diffusion_pytorch_model.safetensors"],
            },
            ANNOTATORS,
        ],
    },
    "sd15": {
        "models": [
            {
                "repo": "Comfy-Org/stable-diffusion-v1-5-archive",
                "name": "Stable Diffusion 1.5 fp16（底模）",
                "base": "Comfy-Org/stable-diffusion-v1-5-archive",
                "files": ["v1-5-pruned-emaonly-fp16.safetensors"],
            },
            {
                "repo": "comfyanonymous/ControlNet-v1-1_fp16_safetensors",
                "name": "OpenPose ControlNet（SD 1.5）",
                "base": "lllyasviel/ControlNet-v1-1",
                "files": ["control_v11p_sd15_openpose_fp16.safetensors"],
            },
            ANNOTATORS,
        ],
    },
}


def compose(d):
    """根据前端传来的参数拼接出标题和完整正向提示词。"""
    parts = [TEMPLATES.get("common", "")]
    for key in ("subject", "style"):
        val = d.get(key)
        if val and key in TEMPLATES and val in TEMPLATES[key]:
            parts.append(TEMPLATES[key][val])
    extra = re.sub(r"\s+", " ", str(d.get("prompt", ""))).strip()
    if extra:
        if NUDE.search(extra):
            raise ValueError("不支持这个描述词。")
        parts.append(extra)
    full_prompt = ", ".join(p for p in parts if p)
    if not full_prompt:
        raise ValueError("请输入或选择画面描述。")
    title = extra or "姿势研习"
    return title, full_prompt


def command(root, work, task):
    """写好任务文件，返回要运行的命令。"""
    backend = task.get("backend")
    dirs = {}
    if backend:
        ckpt, control, _ = (m["repo"].replace("/", "--") for m in BACKENDS[backend]["models"])
        dirs = {"checkpoints": ckpt, "controlnet": control}
    path = Path(work) / "task.json"
    task = {**task, "workflow": backend or "skeleton", "root": str(root), "work": str(work), "model_dirs": dirs}
    path.write_text(json.dumps(task, ensure_ascii=False), encoding="utf-8")
    return [str(Path(root) / "pose-env/bin/python"), str(HERE / "runner.py"), str(path)]
