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
CHOICES = {"style": "styles", "person": "people", "build": "builds", "clothes": "clothes", "light": "lights"}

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
# 照片、改图和视频共用：不生成裸露内容，也不把照片里的人改成裸露
NUDE = re.compile(
    r"裸(?!眼|色|机)|(没有?|不|无|未)穿(着|上)?(任何)?(衣|内衣|裤|裙)|不要(穿)?衣服|脱(光|衣|去衣|掉.{0,4}(衣|裤|裙))|去(掉|除).{0,4}衣服|"
    r"一丝不挂|光着身|露(点|乳|胸|下体)|色情|情色|做爱|性交|乳头|阴(部|道|茎)|生殖器|"
    r"\b(nud(e|es|ity)|naked|nsfw|topless|bottomless|undress\w*|unclothed|porn\w*|erotic\w*|genital\w*|nipples?)\b|"
    r"\b(no|without|remove\s+(her|his|the|their|all)?)\s*(any\s+)?cloth(es|ing)\b",
    re.IGNORECASE,
)
# 这个功能只画穿着衣服的虚构成年人物
BLOCKED = re.compile(
    r"\b(nud\w*|naked|nsfw|topless|undress\w*|unclothed|porn\w*|erotic\w*|sex\w*|genital\w*|nipples?|"
    r"child\w*|kids?|teen\w*|toddler|baby|babies|underage|minors?|schoolgirl|schoolboy|loli\w*|shota\w*)\b",
    re.IGNORECASE,
)


def compose(d):
    """把选项和自由描述变成（中文标题，英文提示词）。选项都可以不指定；选项不对时抛出 KeyError / ValueError。"""
    picked = {k: TEMPLATES[group][str(d[k])] for k, group in CHOICES.items() if d.get(k)}
    extra = " ".join(str(d.get("extra") or "").split())
    if len(extra) > 1000:
        raise ValueError("描述太长了，请控制在 1000 个字母以内。")
    if BLOCKED.search(extra) or NUDE.search(extra):
        raise ValueError("姿势研习只画穿着衣服的虚构成年人物，请改一下描述。")
    if re.search(r"[^\x00-\x7f]", extra):
        raise ValueError("这两个模型看不懂中文，描述请用英文写，或者留空。")
    text = {k: v["text"] for k, v in picked.items()}
    # 不指定时也固定是穿着衣服的虚构成年人
    text.setdefault("person", "fictional adult person")
    text.setdefault("clothes", "fully clothed")
    order = [text.get("style"), extra, text["person"], text.get("build"), text["clothes"], text.get("light"), TEMPLATES["common"]]
    title = " · ".join([v["name"] for v in picked.values()] + ([extra] if extra else []))
    return title or "自由生成", ", ".join(x for x in order if x)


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
