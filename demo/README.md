# Kohaku Pair Demo 0.1.0

**琥珀炉 2.3.0 的可选实验优化器，面向标准 LoRA 训练。** 想尝试新方法、愿意和 AdamW 做对照的用户可以参加。日常训练建议继续用 AdamW。

[下载 Demo 补丁](https://github.com/Yukiha0309/Kohaku-Moss/releases/download/kohaku-pair-demo-v0.1.0/Kohaku-Pair-Demo-0.1.0-for-2.3.0-Windows-x64.zip)　·　[发行说明和校验值](https://github.com/Yukiha0309/Kohaku-Moss/releases/tag/kohaku-pair-demo-v0.1.0)　·　[反馈测试结果](https://github.com/Yukiha0309/Kohaku-Moss/issues/new?template=kohaku-pair-demo.md)

## 这次想验证什么

LoRA 用两个小矩阵一起改变底模。Kohaku Pair 沿用 AdamW 的动量统计，同时看这两个矩阵的更新，扣掉一部分在乘积中相互抵消的变化，再调整各对向量的更新幅度。我们想知道，这样做能否用更少的步数保留画风和细节。

**暂未证明 Pair 优于 AdamW，也没有证据保证减少 40% 步数后效果不变。** 目前只在一张 RTX 4070 SUPER 12 GiB 上做过完整训练。请把 Demo 用在可重复的测试任务上，保留原权重。

## 启用与移除

1. 需要 Windows x64 版 [琥珀炉 2.3.0](https://github.com/Yukiha0309/Kohaku-Moss/releases/tag/kohaku-v2.3.0)。第一次用请先解压主包，通过「安装与修复」准备训练环境。已有可用环境的用户，无需重装 Python、PyTorch 或 CUDA。
2. 等待当前任务结束，退出所有琥珀炉窗口。解压 Demo，把包含 `1-启用 Demo.cmd` 的整个文件夹放到 `琥珀炉.exe` 旁边。保留文件夹中的 `payload`，不要把里面的文件手动覆盖到程序目录。
3. 双击 `1-启用 Demo.cmd`。看到成功提示后重新打开琥珀炉。进入 **训练配置 → 专家模式 → 基本设置**，训练类型选 **LoRA**，优化器选 **Kohaku Pair · Demo**。选择后再校验。新手预设仍使用原来的优化器。
4. 仅支持标准 LoRA 和逐步同步。切换时界面会关掉不兼容的 LoRA+、延迟同步、反馈学习率和 AdamW 融合更新。优化器状态保存在显卡上，请先留出显存余量。导出仍是普通 LoRA，使用者无需安装此补丁。
5. 移除前请先完成要续训的 Pair 任务。退出程序，双击 `2-移除 Demo.cmd`，再打开琥珀炉。正式版无法用 AdamW 接着跑 Pair 的优化器状态。**升级工作台前先移除 Demo**，不要把这个补丁用在其他版本上。

[查看专家模式的选择位置（示例数据）](https://github.com/Yukiha0309/Kohaku-Moss/blob/kohaku-pair-demo-v0.1.0/demo/preview.png)

正常目录示例

```text
Kohaku-Moss-2.3.0/
  琥珀炉.exe
  launcher/
  Kohaku-Pair-Demo-0.1.0/
    1-启用 Demo.cmd
    2-移除 Demo.cmd
    payload/
```

补丁离线运行，只更改 `launcher` 中的 `core.py`、`bridge.py`、`web/app.js`、`web/workbench.js`，并增加 `kohaku_pair.py`。移除时按随附的原版副本还原。遇到未知改动会拒绝覆盖。若切换时断电，重新运行启用或移除脚本即可检查并补齐已知版本。请先备份自己改过的代码。训练环境、数据集、模型、权重和个人设置不在补丁替换范围内。

## 怎样做一次有用的测试

- **先看能否运行。** 选好模型、图集和优化器，准备匹配的离线缓存，在「性能测试 → 训练冒烟」跑 5～10 步。短训能排查报错、耗时和显存问题，无法判断画风。
- **再对照成图。** 新建两个运行名称，从同一个底模、同一批图片开始。保持训练步数、学习率、预热、精度、Rank、Alpha、批量、训练种子、采样提示词和采样种子相同。两组都用逐步同步，关闭 LoRA+、反馈学习率及 AdamW 融合更新。只切换 AdamW 和 Pair。两边用同一个加载器和相同的 LoRA 强度看图。
- **最后试少训。** 先对照自己常用的步数，再缩短训练做一组。总步数变化时余弦衰减通常也会变化，请记录学习率计划。把采样间隔设为总步数的约数，或用最终导出重新出图。看多张图里的笔触、五官、发丝、衣纹和背景，不要只看训练损失。

## 本机测到了什么

用 61 张画风图、MOSS-Image Base、Rank / Alpha 32、BF16 训练、INT8 底模计算，每步 1 张，预热 100 步，余弦衰减。每个设置只跑了一次。原版 AdamW 在 1,220 步导出，每张平均训练 20 次。三组短训均从头跑到 732 步，每张平均 12 次，关闭训练内采样。

| 优化器 | 峰值学习率 | 732 步实耗 | 预热后步时中位数 | 8 个场景中通过数值初筛的张数 |
| --- | ---: | ---: | ---: | ---: |
| AdamW | 0.00010 | 21 分 59 秒 | 1.738 秒 | 2 |
| AdamW | 0.00013 | 21 分 54 秒 | 1.741 秒 | 4 |
| Kohaku Pair | 0.00013 | 22 分 11 秒 | 1.748 秒 | 3 |

实耗包括校验、加载、训练、存档和导出。自动调优在部分形状上选用了不同内核，逐步耗时存在波动。Pair 和同学习率的 AdamW 在双人自拍里都明显偏写实，Pair 的动作场景也出现了结构问题。雨夜、雪景保留了较多笔触。这轮不建议把 732 步当成原版的等效替代。

<details>
<summary>初筛是怎么算的</summary>

统一用最终导出，权重 1.0，同一底模、8 组固定提示词和种子，1024 方图、30 步、CFG 1。每张图与 1,220 步同场景结果比较。相对训练集平均风格的 VGG19 Gram 余弦下降不超过 0.010，灰度平均梯度和绝对拉普拉斯响应均在参考的 90%～110% 之间，才计入表中。阈值只用于本次筛查，噪点、色彩和构图都会影响结果。通过张数不能换算成质量分或成功率，也不能据此给优化器排名。

</details>

## 反馈与隐私

欢迎反馈有效、无变化、变差或报错的案例。[填写 GitHub 测试反馈](https://github.com/Yukiha0309/Kohaku-Moss/issues/new?template=kohaku-pair-demo.md)。请至少提供显卡与显存、训练参数、两个优化器的结果差异和复现步骤。公开 Issue 人人可见，请先去除用户名、绝对路径、密钥和私人提示词。无需提供训练集、模型或完整日志。补丁不会自动上传测试数据。

[查看优化器源码](https://github.com/Yukiha0309/Kohaku-Moss/blob/kohaku-pair-demo-v0.1.0/launcher/kohaku_pair.py)　·　[训练核心](https://github.com/KohakuBlueleaf/KohakuMossTrainer/tree/78416a26f947ea075feb1c4d48db5f069d515c02)　·　[许可](https://github.com/Yukiha0309/Kohaku-Moss/blob/kohaku-pair-demo-v0.1.0/LICENSE)

由 Yukiha0309 维护，ChatGPT 与 Codex 辅助开发。此版本是社区试验，感谢参与测试。
