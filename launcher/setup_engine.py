"""Kohaku Moss offline installer. Only the private standard library is needed."""

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNTIME = HERE / "runtime"
PRIVATE = ROOT / ".km"
STATE = ROOT / "runs" / ".kohaku2"
CATALOG = json.loads((HERE / "resources.json").read_bytes())
sys.path.insert(0, str(HERE))
import downloads  # noqa: E402

MODELS = {"base-int8", "base-bf16", "sft-int8", "sft-bf16"}
MIRRORS = {"auto", "mirror", "official"}
GIB = 2**30


def send(**kw):
    print("@KM" + json.dumps(kw, ensure_ascii=False, allow_nan=False), flush=True)


def read(path):
    try:
        d = json.loads(path.read_bytes())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def pointer(name, pattern):
    try:
        value = (PRIVATE / name).read_text("utf8").strip()
    except OSError:
        return None
    if not re.fullmatch(pattern, value):
        return None
    p = PRIVATE / value
    return p if p.is_dir() and p.resolve().parent == PRIVATE.resolve() else None


def publish(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(value, encoding="utf8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def drive_free(path):
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return 0


def driver():
    try:
        lib = ctypes.WinDLL("nvcuda.dll")
        version = ctypes.c_int()
        count = ctypes.c_int()
        if (
            lib.cuInit(0)
            or lib.cuDriverGetVersion(ctypes.byref(version))
            or lib.cuDeviceGetCount(ctypes.byref(count))
        ):
            return 0, []
        cards = []
        for i in range(count.value):
            major, minor = ctypes.c_int(), ctypes.c_int()
            if not lib.cuDeviceComputeCapability(
                ctypes.byref(major), ctypes.byref(minor), i
            ):
                cards.append(major.value * 10 + minor.value)
        return version.value, cards
    except (OSError, AttributeError):
        return 0, []


def select_cuda(version, cards):
    if not cards:
        return "cu130", False, "未检测到可用的 NVIDIA 显卡，请先安装或更新显卡驱动。"
    if max(cards) < 70:
        return "cu126", False, "显卡计算能力低于 7.0，无法使用本训练环境。"
    if version >= 13000 and max(cards) >= 75:
        return "cu130", True, ""
    if max(cards) >= 100:
        return "cu130", False, "请将 NVIDIA 驱动更新至支持 CUDA 13.0 或更高版本。"
    if version >= 12060:
        return "cu126", True, "旧驱动或较早显卡需要联网补齐 CUDA 12.6 版 PyTorch。"
    return "cu126", False, "请将 NVIDIA 驱动更新至支持 CUDA 12.6 或更高版本。"


def runtime_home():
    managed = pointer("current.txt", r"env-cu1(?:26|30)-[0-9a-f]{10}")
    return managed if managed else ROOT / ".venv"


def present(home):
    site = home / "Lib" / "site-packages"
    if home.parent == PRIVATE:
        try:
            lines = (home / "pyvenv.cfg").read_text("utf8").splitlines()
            base = next(
                (
                    line[7:].strip()
                    for line in lines
                    if line.lower().startswith("home = ")
                ),
                "",
            )
            if (
                Path(base) != RUNTIME / "python"
                or not (site / "kohaku-source.pth").is_file()
            ):
                return False
        except (OSError, ValueError):
            return False
    return (home / "Scripts/python.exe").is_file() and all(
        (site / p).is_file()
        for p in (
            "torch/__init__.py",
            "torch/lib/torch_cuda.dll",
            "transformers/__init__.py",
            "triton/__init__.py",
            "safetensors/__init__.py",
            "kohakuengine/__init__.py",
            "lycoris/__init__.py",
            "PIL/Image.py",
        )
    )


def compiler_status():
    sdk_base = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    vswhere = sdk_base / "Microsoft Visual Studio/Installer/vswhere.exe"
    msvc = False
    if vswhere.is_file():
        try:
            builds = subprocess.check_output(
                [
                    str(vswhere),
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            msvc = bool(builds.strip()) and any(
                (sdk_base / "Windows Kits/10/Include").glob("*/um/Windows.h")
            )
        except (OSError, subprocess.SubprocessError):
            pass
    vc_home = Path(os.environ["SystemRoot"]) / "System32"
    nvcc = pointer("cuda.txt", r"cuda-13-[a-f0-9]{10}")
    nvcc_ok = bool(nvcc and (nvcc / "bin/nvcc.exe").is_file()) or bool(
        shutil.which("nvcc")
    )
    for v in ("CUDA_PATH", "CUDA_HOME"):
        if os.environ.get(v) and (Path(os.environ[v]) / "bin/nvcc.exe").is_file():
            nvcc_ok = True
    return dict(
        nvcc=nvcc_ok,
        msvc=msvc,
        vc=all(
            (vc_home / f).is_file()
            for f in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll")
        ),
    )


def lock_items(tag):
    return [
        x
        for x in CATALOG["packages"]
        if x["name"] not in ("torch", "torchvision") or x["v"].endswith("+" + tag)
    ]


def on_disk(path, entry):
    try:
        return path.is_file() and path.stat().st_size == entry["size"]
    except OSError:
        return False


def weights_root(path):
    if not path:
        stored = read(PRIVATE / "models.json").get("path", "")
        path = stored or str(ROOT / "models")
    if (
        not isinstance(path, str)
        or not Path(path).is_absolute()
        or path.startswith(("\\\\", "//"))
        or "\0" in path
    ):
        raise ValueError("请选择本机模型根目录。")
    target = Path(path).resolve()
    if (
        not target.drive
        or target == Path(target.anchor)
        or (target.exists() and not target.is_dir())
    ):
        raise ValueError("请选择可写的模型目录，不能直接选盘符或文件。")
    return target


def model_files(base, selection):
    variant, fmt = selection.split("-")
    key = "int8_convrot" if fmt == "int8" else "bf16"
    chosen = f"diffusion_models/moss_image_{variant}_{key}.safetensors"
    catalog = CATALOG["models"]

    def item(kind, name, alias=None):
        x = dict(catalog[alias or name], file=name)
        file = base / name
        state = (
            "ready" if on_disk(file, x) else "conflict" if file.exists() else "missing"
        )
        return dict(x, kind=kind, status=state)

    rows = [item("底模", chosen)]
    for kind, names in (
        (
            "文本编码器",
            [
                "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
                "text_encoders/qwen3.5_9b_bf16.safetensors",
            ],
        ),
        ("VAE", ["vae/flux2-vae_small.safetensors", "vae/flux2-vae.safetensors"]),
    ):
        name = next((n for n in names if (base / n).exists()), names[0])
        # Earlier releases used the full VAE under the small file name. Match
        # its known content hash instead of touching the user's existing file.
        alias = (
            names[1]
            if kind == "VAE"
            and name == names[0]
            and on_disk(base / name, catalog[names[1]])
            else None
        )
        rows.append(item(kind, name, alias))
    return rows


def sources(x, mode):
    url = x["url"]
    alt = url.replace("https://huggingface.co/", "https://hf-mirror.com/").replace(
        "https://files.pythonhosted.org/", "https://pypi.tuna.tsinghua.edu.cn/"
    )
    if url == alt or mode == "official":
        return [url]
    if mode == "mirror":
        return [alt]
    return [alt, url] if "pythonhosted.org" in url else [url, alt]


class Installer:
    def __init__(self, req):
        self.req = req
        self.name = req.get("model", "base-int8")
        self.mode = req.get("mirror", "auto")
        if self.name not in MODELS or self.mode not in MIRRORS:
            raise ValueError("未知的模型或下载源。")
        self.base = weights_root(req.get("path"))
        self.tag, self.available, self.reason = select_cuda(*driver())
        self.entries = lock_items(self.tag)
        self.models = model_files(self.base, self.name)
        self.wheels = RUNTIME / "wheels"
        self.job = req.get("job", "")
        self.last = 0
        self.flag = (
            STATE / (self.job + ".stop")
            if re.fullmatch(r"[0-9a-f]{32}", self.job)
            else None
        )

    def inspect(self):
        home = runtime_home()
        present_files = [x for x in self.entries if on_disk(self.wheels / x["file"], x)]
        size = sum(x["size"] for x in self.entries)
        files = [
            {k: x[k] for k in ("kind", "file", "size", "status")} for x in self.models
        ]
        return dict(
            path=str(self.base),
            model=self.name,
            transformer=Path(self.models[0]["file"]).name,
            components=files,
            modelBytes=sum(x["size"] for x in self.models if x["status"] == "missing"),
            free=drive_free(self.base),
            envFree=drive_free(ROOT),
            runtime=dict(
                ready=present(home),
                managed=home.parent == PRIVATE,
                python=CATALOG["python"],
                torch=next(x["v"] for x in self.entries if x["name"] == "torch"),
                cuda=self.tag,
                available=self.available,
                reason=self.reason,
                wheels=len(self.entries),
                local=len(present_files),
                missingBytes=size - sum(x["size"] for x in present_files),
                bytes=size,
            ),
            toolchain=compiler_status(),
        )

    def stop(self):
        if self.flag and self.flag.exists():
            raise RuntimeError("已取消。下次补齐时会复用已下载内容。")

    def message(self, title, stage, detail="", done=0, total=0):
        self.stop()
        self.last = time.monotonic()
        send(progress=title, stage=stage, detail=detail, done=done, total=total)

    def process_files(self, base, items, stage, verify_only=False):
        total = sum(x["size"] for x in items)
        offset = 0
        bad = []
        for i, x in enumerate(items, 1):
            path = base / x["file"]
            if not path.resolve().is_relative_to(base.resolve()):
                raise ValueError("组件目录指向了所选位置之外，请改用普通本地目录。")
            ready = on_disk(path, x)
            title = (
                "校验" if verify_only or ready else "下载"
            ) + f" · {i}/{len(items)}"

            def show(done, n, force=False):
                if force or time.monotonic() - self.last >= 0.3:
                    self.message(
                        title, stage, path.name, min(total, offset + done), total
                    )

            show(0, x["size"], True)
            if verify_only:
                if not downloads.verify(path, x["size"], x["sha256"], show, self.stop):
                    bad.append(path.name)
            else:
                downloads.ensure(
                    path,
                    sources(x, self.mode),
                    x["size"],
                    x["sha256"],
                    show,
                    self.stop,
                    repair=stage != "models",
                )
            offset += x["size"]
        self.message("已完成文件检查", stage, "", total, total)
        return bad

    def run(self, argv, label, env=None, timeout=1800):
        child_env = {
            k: v
            for k, v in os.environ.items()
            if not k.upper().startswith(
                ("UV_", "PIP_", "PYTHON", "VIRTUAL_ENV", "CONDA_")
            )
        }
        child_env.update(
            UV_NO_CONFIG="1",
            UV_NO_PROGRESS="1",
            UV_OFFLINE="1",
            UV_PYTHON_DOWNLOADS="never",
            PYTHONNOUSERSITE="1",
            PYTHONIOENCODING="utf-8",
            PYTHONUTF8="1",
        )
        child_env.update(env or {})
        self.message(label, "install")
        log = PRIVATE / "setup.log"
        started = time.monotonic()
        with log.open("ab") as out:
            out.write(("\n=== " + label + " ===\n").encode())
            out.flush()
            pos = out.tell()
            with subprocess.Popen(
                argv,
                cwd=ROOT,
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            ) as proc:
                try:
                    while proc.poll() is None:
                        self.stop()
                        elapsed = int(time.monotonic() - started)
                        if elapsed > timeout:
                            raise RuntimeError(label + "超时，请检查磁盘和系统权限。")
                        if time.monotonic() - self.last > 1:
                            self.message(label, "install", f"已用 {elapsed} 秒")
                        time.sleep(0.2)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
            if proc.returncode:
                with log.open("rb") as stream:
                    stream.seek(max(pos, log.stat().st_size - 3000))
                    lines = stream.read().decode("utf8", "replace").strip().splitlines()
                reason = next(
                    (line for line in reversed(lines) if line.strip()), "未知错误"
                )
                raise RuntimeError(
                    f"{label}失败。{reason[:240]}　请查看 .km/setup.log。"
                )
        self.stop()

    def probe(self, home):
        if not present(home):
            raise RuntimeError("训练环境不完整，请点击「安装环境」单独重建。")
        script = (
            "import sys, pathlib, importlib.metadata as m;"
            "sys.path.insert(0,str(pathlib.Path('src').resolve()));"
            "import torch, torchvision, transformers, diffusers, triton, safetensors, "
            "lycoris, kohakuengine, kohakuvault, accelerate, PIL;"
            "import kohakumoss, kohakumoss_kernels, kohakumoss_data;"
            "print('Kohaku',sys.version,torch.__version__,torch.version.cuda);"
            "assert torch.version.cuda and torch.cuda.is_available(),'无法使用 NVIDIA CUDA，请检查显卡驱动';"
            "x=torch.ones(16,16,device='cuda');"
            "assert float((x@x)[0,0])==16;"
            "print(torch.cuda.get_device_name(0))"
        )
        self.run(
            [home / "Scripts/python.exe", "-I", "-B", "-X", "utf8", "-c", script],
            "验证训练依赖和显卡计算",
            timeout=480,
        )

    def install_env(self):
        if not self.available:
            raise ValueError(self.reason)
        details = self.inspect()
        # The wheel cache and the newly installed environment coexist during setup.
        if details["envFree"] < details["runtime"]["missingBytes"] + 11 * GIB:
            raise ValueError(
                "程序所在盘空间不足，请为离线安装释放至少 11 GiB，另加需要补下载的安装文件。"
            )
        self.process_files(self.wheels, self.entries, "wheels")
        uv = RUNTIME / "uv.exe"
        if not uv.is_file() or not downloads.verify(
            uv, uv.stat().st_size, CATALOG["uvHash"], lambda *_: None, self.stop
        ):
            raise ValueError("内置安装工具损坏。请先修复程序文件。")
        new_home = PRIVATE / ("env-" + self.tag + "-" + uuid.uuid4().hex[:10])
        # A failed or interrupted install must never replace a working environment.
        new_home.mkdir()
        committed = False
        try:
            self.run(
                [
                    uv,
                    "venv",
                    "--no-python-downloads",
                    "--relocatable",
                    "--allow-existing",
                    "--python",
                    RUNTIME / "python/python.exe",
                    new_home,
                ],
                "创建独立 Python 环境",
            )
            exe = new_home / "Scripts/python.exe"
            files = [self.wheels / x["file"] for x in self.entries]
            self.run(
                [
                    uv,
                    "pip",
                    "install",
                    "--offline",
                    "--no-deps",
                    "--no-index",
                    "--no-cache",
                    "--link-mode",
                    "copy",
                    "--python",
                    exe,
                    *files,
                ],
                "安装 PyTorch 和训练依赖",
                {"TMP": str(PRIVATE), "TEMP": str(PRIVATE)},
            )
            self.run([uv, "pip", "check", "--python", exe], "核对依赖版本")
            site = new_home / "Lib/site-packages"
            # Like the editable upstream installation, imports always use this package's src tree.
            publish(
                site / "kohaku-source.pth", os.path.relpath(ROOT / "src", site) + "\n"
            )
            dist = site / "kohakumoss-0.1.0.dist-info"
            publish(
                dist / "METADATA",
                "Metadata-Version: 2.1\nName: kohakumoss\nVersion: 0.1.0\n",
            )
            self.probe(new_home)
            publish(
                new_home / "kohaku.json",
                json.dumps({"tag": self.tag, "version": CATALOG["version"]}),
            )
            self.stop()
            publish(PRIVATE / "current.txt", new_home.name)
            committed = True
        finally:
            if not committed and new_home.resolve().parent == PRIVATE.resolve():
                shutil.rmtree(new_home, ignore_errors=True)

    def install_nvcc(self):
        base = PRIVATE / "downloads"
        items = list(CATALOG["nvcc"].values())
        self.process_files(base, items, "nvcc")
        home = PRIVATE / ("cuda-13-" + uuid.uuid4().hex[:10])
        home.mkdir()
        committed = False
        try:
            for i, x in enumerate(items):
                self.message(
                    "展开独立 CUDA 编译工具", "unpack", x["file"], i, len(items)
                )
                with zipfile.ZipFile(base / x["file"]) as z:
                    for member in z.infolist():
                        self.stop()
                        p = PurePosixPath(member.filename)
                        if member.is_dir():
                            continue
                        if (
                            p.is_absolute()
                            or ".." in p.parts
                            or "\\" in member.filename
                            or ":" in member.filename
                            or len(p.parts) < 2
                        ):
                            raise ValueError("CUDA 归档路径无效。")
                        dst = home.joinpath(*p.parts[1:])
                        if len(p.parts) == 2:
                            dst = home / "licenses" / x["file"][:-4] / p.name
                        if not dst.resolve().is_relative_to(home.resolve()):
                            raise ValueError("无效的 CUDA 组件位置。")
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        with z.open(member) as src, dst.open("wb") as target:
                            shutil.copyfileobj(src, target)
            if not all(
                (home / r).is_file()
                for r in ("bin/nvcc.exe", "include/cuda_runtime.h", "bin/ptxas.exe")
            ):
                raise ValueError("CUDA 编译工具不完整。")
            self.run(
                [home / "bin/nvcc.exe", "--version"], "检查 NVCC 编译器", timeout=20
            )
            publish(PRIVATE / "cuda.txt", home.name)
            committed = True
        finally:
            if not committed and home.resolve().parent == PRIVATE.resolve():
                shutil.rmtree(home, ignore_errors=True)

    def execute(self):
        if self.req["action"] == "setupInspect":
            return self.inspect()
        if self.req["action"] != "setup" or not self.flag:
            raise ValueError("无效的安装任务。")
        task = self.req.get("task")
        if task not in ("all", "environment", "models", "nvcc", "verify"):
            raise ValueError("未知安装任务。")
        PRIVATE.mkdir(exist_ok=True)
        STATE.mkdir(parents=True, exist_ok=True)
        import msvcrt

        with (STATE / "task.lock").open("a+b") as lock:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise ValueError(
                    "已有训练或安装任务进行中，请等待结束后重试。"
                ) from None
            self.stop()
            issues = []
            if task == "verify":
                issues.extend(
                    self.process_files(self.wheels, self.entries, "wheels", True)
                )
                issues.extend(
                    self.process_files(self.base, self.models, "models", True)
                )
                if present(runtime_home()):
                    self.probe(runtime_home())
                else:
                    issues.append("尚未安装训练环境")
                if issues:
                    return dict(
                        message=f"发现 {len(issues)} 个缺失或校验未通过的项目。"
                        + "、".join(issues[:5]),
                        ok=False,
                        refresh=False,
                    )
                return dict(
                    message="安装文件和模型的 SHA256 校验通过，训练环境与显卡计算正常。",
                    ok=True,
                    refresh=False,
                )
            if task == "nvcc":
                self.install_nvcc()
                return dict(
                    message="独立 CUDA 13 编译工具已安装，仅对本程序生效。",
                    ok=True,
                    refresh=True,
                )
            if task == "environment" or (
                task == "all"
                and (not present(runtime_home()) or self.req.get("broken") is True)
            ):
                self.install_env()
            if task in ("models", "all"):
                for x in self.models:
                    if x["status"] == "conflict":
                        raise ValueError(
                            f"已有文件 {x['file']} 的大小与清单不符，已保留。请换用其他目录或将原文件移走。"
                        )
                self.process_files(self.base, self.models, "models")
                publish(
                    PRIVATE / "models.json",
                    json.dumps(
                        {
                            "path": str(self.base),
                            "model": self.name,
                            "transformer": Path(self.models[0]["file"]).name,
                        },
                        ensure_ascii=False,
                    ),
                )
            return dict(
                message={
                    "all": "训练环境和模型已就绪。",
                    "models": "模型已核验，所需文件已经备齐。",
                    "environment": "独立训练环境已安装，已通过 GPU 计算测试。",
                }[task],
                ok=True,
                refresh=True,
            )


def update_request(req):
    """The bundled interpreter can update even before CUDA is installed."""
    import msvcrt

    from updates import Updates

    client = Updates(notify=lambda message: send(progress=message))
    action = req["action"]
    if action == "workbenchInfo":
        return client.info()
    if action == "workbenchNotice":
        return client.notice(req.get("repository"))
    if action != "workbenchUpdate":
        raise ValueError("无效更新操作。")
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "task.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise ValueError("有任务运行中，请等待结束后再更新。") from None
        return client.request(req)


def main():
    runner = None
    try:
        req = json.loads(sys.stdin.buffer.readline().decode("utf-8-sig"))
        if req.get("action") == "watchRun" or (
            req.get("action") == "setupInspect" and req.get("inspect") == "trainingRun"
        ):
            from run_watch import snapshot

            send(result=snapshot(req.get("path")))
            return 0
        if req.get("action") in ("workbenchInfo", "workbenchNotice", "workbenchUpdate"):
            send(result=update_request(req))
            return 0
        runner = Installer(req)
        send(result=runner.execute())
    except Exception as e:
        send(error=str(e)[:820] or type(e).__name__)
        return 1
    finally:
        if runner and runner.flag:
            runner.flag.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
