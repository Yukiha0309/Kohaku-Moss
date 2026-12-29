using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Runtime.InteropServices;
using System.Security.Cryptography.X509Certificates;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

// This path must work before Python or the WebView2 runtime is present.
static class MicrosoftSetup
{
    const long MaxBytes = 128L * 1024 * 1024;
    const int Chunk = 8 * 1024 * 1024;
    const string Components = "--add Microsoft.VisualStudio.Workload.VCTools" +
        " --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64" +
        " --add Microsoft.VisualStudio.Component.Windows11SDK.26100";

    sealed class Installer
    {
        public string Title, File, Original, Args;
        public Uri Source;
        public Installer(string title, string source, string file, string original = null, string args = "")
        {
            Title = title;
            Source = new Uri(source);
            File = file;
            Original = original ?? file;
            Args = args;
        }
    }

    static Installer Select(string task)
    {
        switch (task) {
            case "vs": return new Installer("Visual Studio 2022 生成工具",
                "https://aka.ms/vs/17/release/vs_BuildTools.exe", "vs_BuildTools.exe", null, Components);
            case "vc": return new Installer("Visual C++ x64 运行库",
                "https://aka.ms/vs/17/release/vc_redist.x64.exe", "vc_redist.x64.exe");
            case "webview": return new Installer("Microsoft Edge WebView2",
                "https://go.microsoft.com/fwlink/p/?LinkId=2124703", "MicrosoftEdgeWebView2Setup.exe",
                "MicrosoftEdgeUpdateSetup.exe");
            default: throw new ArgumentException("未知的微软安装任务。");
        }
    }

    static void CheckDirectory(string directory)
    {
        for (var d = new DirectoryInfo(directory); d != null; d = d.Parent)
            if (!d.Exists || (d.Attributes & FileAttributes.ReparsePoint) != 0)
                throw new IOException("安装目录不可用或包含链接，请使用本地普通文件夹。");
    }

    static string NewFolder(string root)
    {
        if (String.IsNullOrEmpty(root) || !Regex.IsMatch(root, @"^[A-Za-z]:[\\/]") ||
            root.IndexOf(':', 2) >= 0 || Regex.IsMatch(root, @"(?:^|[\\/])\.{1,2}(?:[\\/]|$)"))
            throw new IOException("启动器目录必须使用本地绝对路径。");
        string full = Path.GetFullPath(root);
        if (new DriveInfo(Path.GetPathRoot(full)).DriveType == DriveType.Network)
            throw new IOException("请将启动器放入本地磁盘后再安装组件。");
        CheckDirectory(full);
        string parent = Directory.CreateDirectory(Path.Combine(full, ".km")).FullName;
        CheckDirectory(parent);
        string directory = Path.Combine(parent, "setup-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        CheckDirectory(directory);
        return directory;
    }

    static bool Allowed(Installer app, Uri url)
    {
        if (!url.IsAbsoluteUri || url.Scheme != Uri.UriSchemeHttps || !url.IsDefaultPort ||
            url.UserInfo.Length != 0 || url.Fragment.Length != 0) return false;
        if (app.Source.AbsoluteUri == url.AbsoluteUri) return true;
        if (!url.AbsolutePath.EndsWith("/" + app.File, StringComparison.OrdinalIgnoreCase)) return false;
        string host = url.DnsSafeHost.ToLowerInvariant();
        if (app.Source.Host == "aka.ms")
            return host == "download.visualstudio.microsoft.com" || host == "download.microsoft.com";
        return host == "msedge.sf.dl.delivery.mp.microsoft.com" ||
            host == "msedge.b.tlu.dl.delivery.mp.microsoft.com";
    }

    static async Task<long> Download(Installer app, string file,
        Action<string,string,long,long> progress, CancellationToken token)
    {
        Uri url = app.Source;
        // Roslyn's bare .NET Framework executable can inherit the legacy
        // SSL3/TLS1.0 defaults. Use TLS 1.2 for these Microsoft endpoints.
        ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
        long total = 0, done = 0;
        var buffer = new byte[128 * 1024];
        var elapsed = Stopwatch.StartNew();
        progress("正在下载 " + app.Title, "download", 0, 0);
        using (var output = new FileStream(file, FileMode.CreateNew, FileAccess.Write, FileShare.None,
                                           buffer.Length, FileOptions.Asynchronous))
        {
            // Small bounded ranges also work behind proxies that cap large responses.
            for (int attempt = 0; attempt < 32; ++attempt) {
                token.ThrowIfCancellationRequested();
                if (!Allowed(app, url)) throw new IOException("安装器重定向到未受信任的下载地址，已停止。");
                var request = (HttpWebRequest)WebRequest.Create(url);
                request.AllowAutoRedirect = false;
                request.UserAgent = "KohakuMossTrainer";
                request.Headers[HttpRequestHeader.AcceptEncoding] = "identity";
                if (url != app.Source)
                    request.AddRange(done, Math.Min(done + Chunk, total > 0 ? total : MaxBytes) - 1);
                using (var deadline = CancellationTokenSource.CreateLinkedTokenSource(token))
                using (deadline.Token.Register(request.Abort)) {
                    deadline.CancelAfter(45000);
                    using (var response = (HttpWebResponse)await request.GetResponseAsync()) {
                        int status = (int)response.StatusCode;
                        if (status == 301 || status == 302 || status == 303 || status == 307 || status == 308) {
                            Uri next;
                            if (!Uri.TryCreate(url, response.Headers["Location"], out next) || !Allowed(app, next))
                                throw new IOException("安装器地址重定向不安全，已停止。");
                            url = next;
                            continue;
                        }
                        long end;
                        if (status == 206) {
                            Match m = Regex.Match(response.Headers["Content-Range"] ?? "",
                                @"^bytes ([0-9]{1,12})-([0-9]{1,12})/([0-9]{1,12})$", RegexOptions.IgnoreCase);
                            if (!m.Success || long.Parse(m.Groups[1].Value) != done)
                                throw new IOException("安装器分段下载的起始位置不匹配。");
                            end = long.Parse(m.Groups[2].Value) + 1;
                            long size = long.Parse(m.Groups[3].Value);
                            if ((total != 0 && total != size) || end <= done || end > size ||
                                (response.ContentLength >= 0 && response.ContentLength != end - done))
                                throw new IOException("安装器分段长度不匹配。");
                            total = size;
                        } else if (status == 200 && done == 0) {
                            total = end = Math.Max(0, response.ContentLength);
                        } else throw new IOException("微软服务器未返回完整的安装器。");
                        if (total > MaxBytes || (!String.IsNullOrEmpty(response.ContentEncoding) &&
                            !String.Equals(response.ContentEncoding, "identity", StringComparison.OrdinalIgnoreCase)))
                            throw new IOException("安装器大小或文件编码异常，已停止。");
                        using (var input = response.GetResponseStream()) {
                            for (;;) {
                                deadline.CancelAfter(45000);
                                int n = await input.ReadAsync(buffer, 0, buffer.Length, deadline.Token);
                                token.ThrowIfCancellationRequested();
                                if (n == 0) break;
                                if (done + n > MaxBytes || (end > 0 && done + n > end))
                                    throw new IOException("安装器超过预期文件长度。");
                                await output.WriteAsync(buffer, 0, n, token);
                                done += n;
                                if (elapsed.ElapsedMilliseconds >= 150) {
                                    progress("正在下载 " + app.Title, "download", done, total);
                                    elapsed.Restart();
                                }
                            }
                        }
                        if (done == 0 || (end > 0 && done != end))
                            throw new IOException("安装器下载中断，请重试。");
                        if (total == 0 || done == total) {
                            await output.FlushAsync(token);
                            progress("下载完成", "download", done, done);
                            return done;
                        }
                    }
                }
            }
        }
        throw new IOException("微软安装器重定向或分段次数异常。");
    }

    [StructLayout(LayoutKind.Sequential)]
    struct TrustFile {
        public uint Size;
        public IntPtr Path, Handle, Subject;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct TrustData {
        public uint Size;
        public IntPtr Policy, Client;
        public uint UI, Revocation, Choice;
        public IntPtr File;
        public uint Action;
        public IntPtr State, Url;
        public uint Flags, Context;
        public IntPtr SignatureSettings;
    }

    // Only the fixed prefix of CRYPT_PROVIDER_CERT is needed here.
    [StructLayout(LayoutKind.Sequential)]
    struct ProviderCert {
        public uint Size;
        public IntPtr Context;
    }

    [DllImport("wintrust.dll", ExactSpelling=true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    static extern int WinVerifyTrust(IntPtr hwnd, ref Guid action, ref TrustData data);
    [DllImport("wintrust.dll", ExactSpelling=true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    static extern IntPtr WTHelperProvDataFromStateData(IntPtr state);
    [DllImport("wintrust.dll", ExactSpelling=true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    static extern IntPtr WTHelperGetProvSignerFromChain(IntPtr data, uint index, int counter, uint counterIndex);
    [DllImport("wintrust.dll", ExactSpelling=true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    static extern IntPtr WTHelperGetProvCertFromChain(IntPtr signer, uint index);

    static void Verify(Installer app, FileStream file)
    {
        var policy = new Guid("00AAC56B-CD44-11D0-8CC2-00C04FC295EE");
        var data = new TrustData {
            Size=(uint)Marshal.SizeOf(typeof(TrustData)), UI=2, Revocation=1,
            Choice=1, Action=1, Flags=0x80 // chain revocation excluding the root
        };
        var info = new TrustFile {
            Size=(uint)Marshal.SizeOf(typeof(TrustFile)), Handle=file.SafeFileHandle.DangerousGetHandle()
        };
        try {
            info.Path = Marshal.StringToCoTaskMemUni(file.Name);
            data.File = Marshal.AllocHGlobal((int)info.Size);
            Marshal.StructureToPtr(info, data.File, false);
            int status = WinVerifyTrust(new IntPtr(-1), ref policy, ref data);
            if (status != 0)
                throw new InvalidDataException("微软安装器签名验证失败，已阻止启动。错误码 0x" + status.ToString("X8"));
            // Check the actual signer selected by WinVerifyTrust, not an unrelated
            // embedded certificate (a PE can contain multiple signatures).
            var provider = WTHelperProvDataFromStateData(data.State);
            var signer = provider == IntPtr.Zero ? IntPtr.Zero : WTHelperGetProvSignerFromChain(provider, 0, 0, 0);
            var leaf = signer == IntPtr.Zero ? IntPtr.Zero : WTHelperGetProvCertFromChain(signer, 0);
            var context = leaf == IntPtr.Zero ? IntPtr.Zero : Marshal.PtrToStructure<ProviderCert>(leaf).Context;
            if (context == IntPtr.Zero) throw new InvalidDataException("找不到安装器的签名发布者。");
            using (var cert = new X509Certificate2(context)) {
                if (!String.Equals(cert.GetNameInfo(X509NameType.SimpleName, false), "Microsoft Corporation",
                                   StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("此安装器的签名发布者不是 Microsoft Corporation。");
            }
            var version = FileVersionInfo.GetVersionInfo(file.Name);
            if (!String.Equals(version.OriginalFilename, app.Original, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("安装器产品与所选组件不一致，已阻止启动。");
        } finally {
            if (data.State != IntPtr.Zero) {
                data.Action = 2; // WTD_STATEACTION_CLOSE
                WinVerifyTrust(new IntPtr(-1), ref policy, ref data);
            }
            Marshal.FreeHGlobal(data.File);
            Marshal.FreeCoTaskMem(info.Path);
        }
    }

    static void Launch(Installer app, string file)
    {
#if QA
        throw new InvalidOperationException("测试模式已阻止打开安装向导。");
#else
        var start = new ProcessStartInfo(file, app.Args) {
            WorkingDirectory = Path.GetDirectoryName(file), UseShellExecute = true,
            WindowStyle = ProcessWindowStyle.Normal
        };
        // Only the fixed, signed executable is opened. No command interpreter.
        if (app.Args.Length != 0) start.Verb = "runas";
        try {
            using (var process = Process.Start(start)) {
                if (process == null) throw new InvalidOperationException("系统未能打开安装向导。");
            }
        } catch (Win32Exception e) when (e.NativeErrorCode == 1223) {
            throw new InvalidOperationException("已取消 Windows 安装授权。");
        }
#endif
    }

    public static async Task<string> Start(string task, string root,
        Action<string,string,long,long> progress, CancellationToken token)
    {
        var app = Select(task);
        token.ThrowIfCancellationRequested();
        string folder = NewFolder(root);
        string file = Path.Combine(folder, app.File);
        bool started = false;
        try {
            long length;
            try {
                length = await Download(app, file, progress, token);
            } catch (Exception e) when (e is WebException || e is OperationCanceledException || token.IsCancellationRequested) {
                token.ThrowIfCancellationRequested();
                throw new IOException("无法下载微软安装器，请检查网络和系统时间后重试。");
            }
            token.ThrowIfCancellationRequested();
            progress("正在验证微软数字签名", "verify", length, length);
            CheckDirectory(folder);
            if ((File.GetAttributes(file) & FileAttributes.ReparsePoint) != 0)
                throw new IOException("安装器路径包含链接，已阻止启动。");
            // Hold a read-only, non-delete-sharing handle through process creation.
            using (var input = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read)) {
                await Task.Run(() => Verify(app, input), token);
                token.ThrowIfCancellationRequested();
                progress("正在打开 " + app.Title + " 安装向导", "external", length, length);
                await Task.Yield();
                CheckDirectory(folder);
                Launch(app, file);
                started = true;
            }
            return "已打开 " + app.Title + " 安装向导。请在向导中完成安装，然后返回琥珀炉重新检查。";
        } finally {
            if (!started) {
                try {
                    CheckDirectory(folder);
                    File.Delete(file);
                    Directory.Delete(folder, false);
                } catch (IOException) { }
                  catch (UnauthorizedAccessException) { }
            }
        }
    }
}
