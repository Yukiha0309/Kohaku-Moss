# 构建和验证 Kohaku Pair Demo 0.1.0

使用当前标签下的源码、Windows x64 和 Python 3.13。把校验过的 [2.3.0 Windows 主包](https://github.com/Yukiha0309/Kohaku-Moss/releases/download/kohaku-v2.3.0/Kohaku-Moss-2.3.0-Windows-x64.zip) 放在源码目录外。以下命令从源码根目录执行，按实际位置调整路径。

```powershell
$base = "..\Kohaku-Moss-2.3.0-Windows-x64.zip"
python -B -X utf8 .\demo\build.py $base
$patch = ".\dist\pair-demo-0.1.0\Kohaku-Pair-Demo-0.1.0-for-2.3.0-Windows-x64.zip"
python -B -X utf8 .\demo\test_overlay.py $base $patch
```

构建工具按固定清单取文件，原版恢复副本来自已校验的主包。检查补丁内置摘要和目标文件，两侧都通过后才逐个替换。中途失败会尝试回滚。中断后只接受两种已知版本的字节，未知改动不会自动覆盖。压缩包的 SHA-256 供对照下载内容，未附独立的发布者数字签名。

`test_overlay.py` 在临时目录使用主包自带的 Python 和补丁附带的两个 CMD 脚本，覆盖版本不符、占用、未完成的更新、手工修改、缺件或损坏、部分写入、重复启用和移除。工作台和显卡测试方式见 [构建说明](../launcher/BUILD.md)。

## 算法范围

每对 LoRA 因子分别有一行 $a$ 和一列 $b$，Adam 更新方向记为 $u$ 和 $v$。以外积的形式看，更新对乘积的一阶影响与 $va+bu$ 成正比。将方向换为 $u-ha$ 和 $v+hb$ 时，两项补偿在一阶抵消。实现按均方度量选择 $h$，并用一阶外积更新的均方，给每对方向设置有界的相对系数，再按层重新归一化。归一化保持各秩分量的一阶能量之和，未包含不同秩之间的交叉项。有限学习率的二阶项、后续动量和实际图像结果仍可能改变。

[优化器实现](../launcher/kohaku_pair.py) 使用上游的优化器工厂，保留 FP32 一阶矩和二阶矩。校验参数名称、配对、形状和状态版本。[测试](../launcher/test_kohaku_pair.py) 覆盖抵消方向、调节范围、关闭修正后与 AdamW 的数值对照、存档恢复及错误输入。

相关研究包括 [LoRA+](https://proceedings.mlr.press/v235/hayou24a.html)、[LoRA-Pro](https://arxiv.org/abs/2407.18242) 与 [Balanced LoRA](https://arxiv.org/abs/2605.31484)。本 Demo 用于社区测试，未对学术首创性作出判断。
