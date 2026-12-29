# 开发与构建

此仓库使用独立 Git 历史。训练核心对应 [KohakuMossTrainer 的 78416a2](https://github.com/KohakuBlueleaf/KohakuMossTrainer/tree/78416a26f947ea075feb1c4d48db5f069d515c02)。`launcher/upstream-files.json` 记录交付给用户的上游文件及校验值。打包时恢复上游的 README 并逐个核验。切换核心要同时审核清单、兼容性标记和安装依赖，重新测试完整包。

## 运行测试

在仓库根目录使用 PowerShell 7。选用已安装训练依赖的 Python 3.13 环境，可将下面的 `$py` 换成完整包安装后 `.km\env-*\Scripts\python.exe` 的路径。图形界面测试需要 Node.js 和 Chrome 或 Edge。部分测试依赖 NVIDIA 显卡和本机 CUDA 编译工具。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONPATH = "$PWD\launcher;$PWD\src;$PWD"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
& $py -B -m unittest discover -s launcher -p "test*.py"
node --test launcher/test_guidance_ui.js launcher/test_monitor_ui.js launcher/test_workbench_ui.js
```

## 构建 Windows x64 完整包

1. 准备 VS 2022 Build Tools、MSBuild、.NET Framework 4.8、PowerShell 7 和 Python 3.13。若需重编显卡测试程序，另备 MSVC、Windows SDK、CUDA 13.0 及训练依赖。
2. 从 [2.3.0 发行页](https://github.com/Yukiha0309/Kohaku-Moss/releases/tag/kohaku-v2.3.0) 下载主包和补充包，对照 `SHA256SUMS.txt` 核验，再解压至同一位置。只将合并后的 `launcher/bin/` 与 `launcher/runtime/` 复制到本地源码树的相同位置。两者包含 WebView2 组件、显卡测试程序、Python、uv 和依赖，均已由 Git 忽略。不要上传安装过的工作目录。
3. `launcher/src/build.ps1` 编译原生窗口，`launcher/src/build_probe.py` 用于重编显卡测试程序。完整包脚本会自动编译窗口、嵌入修复副本并检查依赖。运行以下命令生成 `dist/` 中的 ZIP 与校验值。

```powershell
& $py -I -B -X utf8 .\launcher\src\package.py --github
```

`Complete-Windows-x64.zip` 是本地完整包。GitHub 使用 `Windows-x64.zip` 和 `Offline-PyTorch-cu130-x64.zip` 两个互补的归档。发布前要在全新目录检查联网版的缺件提示、合并后依赖完整性和实际安装结果。

## 发布工作台更新

只改界面和兼容的 Python 工作台文件时，按[更新说明](更新说明.md)增加版本号、测试、提交并推送，再为该提交发布正式 Release。发布清单直接使用 Git 提交中的字节。单独推送源码不会触发客户端安装，预发布版和草稿不会作为正式版分发。程序读取本地设置或默认的 `Yukiha0309/Kohaku-Moss`。维护自己的分支时须同步调整 `launcher/updates.py` 的 `PUBLISHER`、说明文档、测试期望和发布目标。

发布前请复核 `git status`、已暂存文件及历史。训练数据、模型、密钥、个人设置、缓存和本机环境均应留在自己的电脑上。
