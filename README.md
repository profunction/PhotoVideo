# AI Studio

在自己的 Mac 上生成照片和视频的中文 App。文字生图、图片生图、姿势研习、文字生视频、图片生视频都在一个 App 里，一次只运行一个任务，做完再做下一个。

| 页面 | 程序 | 模型 |
|---|---|---|
| 照片 | [mflux](https://github.com/filipstrand/mflux) 0.25.0 | Z-Image Turbo，4-bit |
| 照片（改图） | 同上 | FLUX.2 Klein 4B，4-bit |
| 姿势研习 | [ComfyUI](https://github.com/comfyanonymous/ComfyUI) 0.50.0 + [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux) | SDXL 或 SD 1.5，加 OpenPose ControlNet |
| 扩成全身 | 同上 ComfyUI | SD 1.5 修补模型（专用 inpainting） |
| 视频 | [ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx) 0.19.1 | LTX-2.3 int4，另需 Gemma 3 12B 4-bit 理解提示词 |

需要：Apple 芯片、macOS 14 以上、16GB 内存。

> 状态：界面、排队、取消和报错已用假的生成程序测试过；**还没有在真实 Mac 上安装和生成过**。
> 16GB 内存能否跑动视频，要以实际测试为准。

## 安装

打开“终端”（按 Command + 空格，输入“终端”，回车），粘贴下面这行，回车：

```bash
curl -fsSL https://raw.githubusercontent.com/profunction/PhotoVideo/claude/intelligent-cannon-wrmukt/install.sh | bash
```

脚本先检查 macOS、芯片、内存和硬盘，不符合就停下。它不需要管理员密码，不删除文件，也不会下载模型。

## 使用

1. 双击“应用程序”里的 **AI Studio**，浏览器会打开界面。
2. 第一次使用时，界面会列出模型的实际大小和许可证。勾选同意后才下载；中断后可以接着下。
3. **先在“照片”页生成一张 768×768 的图。** 成功后再去“视频”页下载模型，试一段 2 秒的视频。
4. 图片生图片：在“照片”页把“方式”改成“按要求改图”（需另外下载改图模型）或“照着图片重画”（用照片模型，不用再下载）。
5. 姿势研习：选参考图 → 提取骨架 → 确认预览 → 用英文自由描述 → 生成。
6. 扩成全身：打开一张半身作品或在改图时选好照片，点“扩成全身”。原图放在加高画布的上方，下半身由修补模型补画，脸和上半身像素会贴回。
7. 点开作品再点“删除”，会永久删除作品和它用到的原图；“清空放进来的照片”会删除所有放进来的照片，作品保留。
8. 作品保存在 `~/AIStudio/outputs`。

退出：点界面右上角“退出”，或在程序坞的 AI Studio 图标上点右键选“退出”，后台程序会一起停止。
只关掉网页的话，没有任务时约 3 分钟后自动退出；有任务时会先做完。

联网：只有安装、查询模型信息和下载模型时联网。生成时强制离线，不上传任何内容。

## 更新

重新运行一次上面的安装命令。模型和作品会保留。

## 卸载

先退出 AI Studio，把 `~/AIStudio/outputs` 里想留的作品移走，再把下面两项拖进废纸篓：

- “应用程序”里的 AI Studio
- 个人文件夹里的 `AIStudio` 文件夹（程序、模型、作品和日志都在里面）

## 姿势研习

参考图只用来提取骨架（脸部识别关闭）。出图时程序只拿到骨架图，拿不到参考照片，所以画出来的是全新的虚构人物。

**使用范围：** 仅供私人艺术研习，只画穿着衣服的虚构成年人物。不做换脸、真人身份迁移或裸露改图，不涉及未成年人。请遵守所在地法规和各模型的许可证。

| 模型 | 下载约 | 16GB 内存 |
|---|---|---|
| SDXL + ControlNet | 9.9 GB | 能放下但偏紧，请关掉其他软件 |
| SD 1.5 fp16 + ControlNet | 3.4 GB | 比较宽松，也更快。先画 3/4 大小再放大细化 |
| SD 1.5 修补（扩成全身） | 4.3 GB | 画布最大 512×1024，16GB 比较宽松 |

实际大小以 App 里显示的为准。ComfyUI 每次任务单独启动，跑完就关闭，归还内存；启动后会先确认正在使用 GPU（MPS），否则停止。
默认不加 `--force-fp16`，由 ComfyUI 自动选择精度。

工作流在 `app/pose/workflows/`（ComfyUI 的 API 格式）。想在 ComfyUI 自己的界面里用，见 [comfyui/README.md](comfyui/README.md)，那是另外一份独立安装，用 App 的话不需要。

## 开发

```bash
python3 -m unittest discover tests
```

- `install.sh`：安装和更新，版本号固定在文件开头
- `app/server.py`：本地服务和任务队列，只用标准库
- `app/index.html`：界面
- `app/pose/`：姿势研习和扩成全身。`backend.py` 是后端接口（以后可接 mflux），`runner.py` 负责启停 ComfyUI，`outpaint.py` 负责铺画布和遮罩
- `app/launcher.applescript`：编译成 AI Studio.app
