# 姿势参考图（ComfyUI）

照片 → 只提取骨架 → 按文字描述生成一个全新的虚构成年人物。
照片只连到“提取骨架”节点，脸部识别已关闭，所以原照片里人的长相不会进入生成过程。

> 在云端验证过：依赖能安装，ComfyUI、Manager 和姿势节点能启动，工作流能载入并通过校验。
> **还没有在真实 Mac 上出过图。**

```bash
curl -fsSL https://raw.githubusercontent.com/profunction/PhotoVideo/claude/intelligent-cannon-wrmukt/comfyui/setup.sh | bash
```

```bash
~/PoseStudio/models.sh
```

```bash
~/PoseStudio/start.sh
```

| 文件 | 位置（在 `~/PoseStudio/ComfyUI/` 下） |
|---|---|
| `sd_xl_base_1.0.safetensors` | `models/checkpoints/` |
| `openpose-sdxl-xinsir.safetensors` | `models/controlnet/` |
| 姿势识别模型（自动下载） | `custom_nodes/comfyui_controlnet_aux/ckpts/` |
| `pose_reference.json` | `user/default/workflows/` |
| 生成的图片 | `output/pose_ref/` |

卸载：停止 ComfyUI，移走想留的图片，把个人文件夹里的 `PoseStudio` 拖进废纸篓。
