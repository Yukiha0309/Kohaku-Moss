# 琥珀炉 · Kohaku Moss

在 Windows 上训练 MOSS-Image LoRA。选好图集和模型，就能估算训练量、预览各轮采样，随时查看进度和预计完成时间。支持浅色与深色主题。

**项目维护**　[Yukiha0309](https://github.com/Yukiha0309)　 ·　 **AI 辅助开发**　OpenAI [ChatGPT](https://chatgpt.com/) 与 [Codex](https://openai.com/codex/)

**[工作台 2.3.1 · 更新说明](https://github.com/Yukiha0309/Kohaku-Moss/releases/tag/kohaku-v2.3.1)**　·　[首次安装 Windows 主包](https://github.com/Yukiha0309/Kohaku-Moss/releases/download/kohaku-v2.3.0/Kohaku-Moss-2.3.0-Windows-x64.zip)　·　[使用说明](launcher/README.md)　·　[更新与回滚](launcher/更新说明.md)

已有 2.3.0 的用户请在任务结束后打开「启动器设置 → 版本更新 → 检查更新 → 一键更新」，然后重启。无需重新下载主包。2.3.1 新增「实时监控 → 选择训练目录」，可只读查看旧窗口启动的任务，暂停和停止仍由原窗口操作。

> **[Kohaku Pair Demo 0.1.0](https://github.com/Yukiha0309/Kohaku-Moss/releases/tag/kohaku-pair-demo-v0.1.0) 仅适配 2.3.0**。已启用的用户请先完成需要续训的 Pair 任务，关闭启动器并运行补丁里的 `2-移除 Demo.cmd`，再更新工作台。实验结果尚未证实可以无损减少步数。[反馈结果](https://github.com/Yukiha0309/Kohaku-Moss/issues/new?template=kohaku-pair-demo.md)

![琥珀炉新手模式，展示四种训练方案、训练量估算、GPU 驻留规划和出图间隔](launcher/assets/training.png)

## 我该下哪个文件？

| 你的情况 | 下载和操作 |
| --- | --- |
| 第一次用，电脑能联网 | 下载 [2.3.0 Windows 主包，约 301 MB](https://github.com/Yukiha0309/Kohaku-Moss/releases/download/kohaku-v2.3.0/Kohaku-Moss-2.3.0-Windows-x64.zip)。完整解压后双击 **琥珀炉.exe**，在「启动器设置」更新至 2.3.1，再按需安装训练环境。 |
| 想提前备好 CUDA 13.0 训练依赖 | 下载主包和 [PyTorch 补充包，约 1.99 GB](https://github.com/Yukiha0309/Kohaku-Moss/releases/download/kohaku-v2.3.0/Kohaku-Moss-2.3.0-Offline-PyTorch-cu130-x64.zip)。两个 ZIP 解压到同一个位置，合并成一个 `Kohaku-Moss-2.3.0` 文件夹。 |
| 已经安装了工作台 | 打开「启动器设置 → 版本更新」，点击「检查更新」，有新版时确认安装并重启。 |
| 窗口启动时报 WebView2 加载错误 0x80131515 | 确认来自可信发布包并已完整解压到本机。[下载 WebView2.config](https://github.com/Yukiha0309/Kohaku-Moss/releases/download/kohaku-v2.3.1/WebView2.config)，另存为 `琥珀炉.exe.config`，放在 `琥珀炉.exe` 旁边后重试。已有同名配置先备份。 |

[下载 SHA-256 校验值](https://github.com/Yukiha0309/Kohaku-Moss/releases/download/kohaku-v2.3.0/SHA256SUMS.txt)。GitHub 的 **Source code** 是给开发者的源码，日常使用请下载上表里的 ZIP。

**运行条件**　Windows 10/11 x64、兼容 CUDA 的 NVIDIA 显卡与驱动、.NET Framework 4.8、WebView2。解压后至少再留 11 GiB 给训练环境，另留下载、模型、图集和输出空间。部分显卡或驱动需要联网补齐 CUDA 12.6 依赖。系统运行库、编译工具和模型需另外准备，安装页提供检测与下载入口。

## 第一次训练

1. **准备环境。** 将主包解压到可写的短路径，例如 `D:\Kohaku`。在「安装与修复」里选择底模版本。有现成模型可以选包含 `diffusion_models`、`text_encoders`、`vae` 的根目录。缺少文件时先核对下载量，再点安装。
2. **选择图集。** 打开「训练配置 → 新手模式」，首次可从「均衡」开始。填好任务名、模型、带标注的图集和保存位置。右侧能看到每张图预计训练几次、显存规划和采样安排。
3. **决定什么时候看效果。** 添加采样提示词并设置间隔。例如总共 1,200 步，每 300 步采样，填两条提示词，正常完成时共出 4 轮、8 张图。中途权重另按存档间隔保存。
4. **校验并开训。** 「实时监控」会显示采样图、损失曲线与预计完成时间。需要中断时点「暂停」，等到显示「已暂停」再退出。下次从原目录继续。

## 还可以做什么

- **概念滑块**支持文本引导和配对图片。训练一个 LoRA，在支持负权重的加载器里调节两端的概念变化。强度为 0 时关闭该 LoRA。
- **专家模式**可以调整学习率、LoRA+ 倍率、精度、显存策略和内核选项。[优化器实测](launcher/优化器实测.md)给出特定工作负载下的更新耗时与状态显存。
- **数据工坊与性能测试**可以检查图集和缓存、比较短训表现。不同硬件建议用自己的素材复测。
- **启动时检查更新**默认开启，可以在设置中关闭。兼容的小版本只下载发生变化的工作台文件。训练环境、模型、个人预设和训练记录保留在本机。

<details>
<summary>查看深色主题与更新设置</summary>

![深色主题的启动器设置和 GitHub 更新来源](launcher/assets/settings.png)

</details>

界面截图使用示例数据。反馈问题时请附版本、显卡型号、操作步骤和脱敏后的错误信息，避免上传整个训练目录、私人图片、提示词或账号凭据。

## 项目来源与开发

琥珀炉是独立维护的第三方桌面应用。训练核心来自 [KohakuBlueleaf/KohakuMossTrainer](https://github.com/KohakuBlueleaf/KohakuMossTrainer/tree/78416a26f947ea075feb1c4d48db5f069d515c02)，保留了[上游介绍](UPSTREAM.md)与 [KohakuMoss License](LICENSE)。桌面工作台、安装、更新及训练扩展位于 `launcher/`，部分兼容模块位于 `frontend/`。第三方组件和模型各自适用其原有许可。

[开发与构建](launcher/BUILD.md)　·　[发布兼容更新](launcher/更新说明.md)　·　[反馈问题](https://github.com/Yukiha0309/Kohaku-Moss/issues)
