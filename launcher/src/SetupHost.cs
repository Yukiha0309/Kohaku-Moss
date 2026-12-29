using System;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Linq;
using System.Security.Cryptography;
using System.IO.Compression;
using System.Reflection;
using System.Windows.Forms;
using System.Diagnostics;
using System.Text.RegularExpressions;
using Microsoft.Web.WebView2.Core;
using Dict=System.Collections.Generic.Dictionary<string,object>;

static partial class Program {
    // Usable even when the web UI itself is unreadable.
    static void RepairAtStartup(){
        var state=LocalPath("runs/.kohaku2/task.lock");
        Directory.CreateDirectory(Path.GetDirectoryName(state));
        using(var mutex=new FileStream(state,FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.ReadWrite)){
            try{mutex.Lock(0,1);}catch(IOException){throw new IOException("当前有任务运行，结束任务后再修复。");}
            try{
                var count=SyncContent(true);
                if(count<0)throw new IOException("开发版没有内置修复副本，请使用完整包。");
#if !QA
                MessageBox.Show("离线修复完成，已恢复 "+count+" 个文件。","Kohaku Moss");
#endif
            }finally{mutex.Unlock(0,1);}
        }
    }
    static string Digest(Stream s){
        using(var sha=SHA256.Create())return BitConverter.ToString(sha.ComputeHash(s)).Replace("-","").ToLowerInvariant();
    }
    static string LocalPath(string relative){
        string parent=Path.GetFullPath(Root).TrimEnd('\\')+"\\";
        string full=Path.GetFullPath(Path.Combine(parent,relative.Replace('/','\\')));
        if(relative.Contains(":") || !full.StartsWith(parent,StringComparison.OrdinalIgnoreCase))
            throw new IOException("安装文件路径超出当前目录。");
        for(string p=full;p!=null&&p.Length>parent.Length;p=Path.GetDirectoryName(p))
            if((File.Exists(p)||Directory.Exists(p))&&(File.GetAttributes(p)&FileAttributes.ReparsePoint)!=0)
                throw new IOException("程序文件不能指向其他目录。请在独立目录内解压。");
        return full;
    }
    public static int SyncContent(bool repair, CancellationToken token=default(CancellationToken)){
        // The recovery image contains application files only. Never scan user directories.
        using(var raw=Assembly.GetExecutingAssembly().GetManifestResourceStream("Kohaku.Release")){
            if(raw==null)return -1;
            using(var zip=new ZipArchive(raw,ZipArchiveMode.Read,false,Encoding.UTF8)){
                var manifest=zip.GetEntry("hashes.txt");
                int count=0;
                string stamp=DateTime.UtcNow.ToString("yyyyMMddHHmmss")+"-"+Guid.NewGuid().ToString("N").Substring(0,8);
                using(var f=new StreamReader(manifest.Open(),Encoding.UTF8)){
                    var rows=f.ReadToEnd().Split(new[]{'\n'},StringSplitOptions.RemoveEmptyEntries);
                    foreach(string row in rows){
                        token.ThrowIfCancellationRequested();
                        string name=row.Substring(66).TrimEnd('\r');
                        string expected=row.Substring(0,64);
                        string dest=Path.Combine(Root,name.Replace('/','\\'));
                        bool exists=File.Exists(dest);
                        if(exists&&!repair)continue;
                        dest=LocalPath(name);
                        if(exists){
                            using(var file=File.OpenRead(dest))if(expected==Digest(file))continue;
                        }
                        Directory.CreateDirectory(Path.GetDirectoryName(dest));
                        string temp=dest+"."+Guid.NewGuid().ToString("N").Substring(0,10)+".tmp";
                        try{
                            using(var item=zip.GetEntry(name).Open())
                            using(var file=new FileStream(temp,FileMode.CreateNew,FileAccess.ReadWrite,FileShare.None)){
                                item.CopyTo(file);
                                file.Flush(true);file.Position=0;
                                if(expected!=Digest(file))throw new IOException("内置恢复副本损坏，请重新解压完整包。");
                            }
                            if(exists){
                                string backup=LocalPath(".km/backups/"+stamp+"/"+name);
                                Directory.CreateDirectory(Path.GetDirectoryName(backup));
                                File.Replace(temp,dest,backup);
                            }else File.Move(temp,dest);
                            count++;
                        }finally{if(File.Exists(temp))File.Delete(temp);}
                    }
                }
                return count;
            }
        }
    }
}
partial class Window {
    bool canPause=false,pausePending=false,installingExternal=false;
    CancellationTokenSource installerCancel;
    static string StatePath=>Path.Combine(root,@"runs\.kohaku2");
    static string BootstrapPython=>Path.Combine(root,@"launcher\runtime\python\python.exe");
    static bool SetupAvailable=>File.Exists(Path.Combine(root,@"launcher\setup_engine.py"));
    static string LocalChoice(string file,string pattern){
        string store=Path.Combine(root,".km"), marker=Path.Combine(store,file);
        if(!File.Exists(marker))return null;
        string name=File.ReadAllText(marker).Trim();
        if(!Regex.IsMatch(name,"^"+pattern+"$"))return null;
        string dir=Path.Combine(store,name);
        if(!Directory.Exists(dir)||(File.GetAttributes(dir)&FileAttributes.ReparsePoint)!=0)return null;
        return dir;
    }
    static string Managed=>LocalChoice("current.txt","env-cu1(26|30)-[0-9a-f]{10}");
    static string RuntimeFolder()=>Managed??Path.Combine(root,".venv");
    static bool RuntimeBroken(){
        string folder=RuntimeFolder(),site=Path.Combine(folder,@"Lib\site-packages");
        if(Managed!=null){
            try{
                var home=File.ReadLines(Path.Combine(folder,"pyvenv.cfg"))
                    .FirstOrDefault(x=>x.StartsWith("home = ",StringComparison.OrdinalIgnoreCase));
                if(home==null||!String.Equals(home.Substring(7).Trim(),Path.GetDirectoryName(BootstrapPython),StringComparison.OrdinalIgnoreCase)
                    ||!File.Exists(Path.Combine(site,"kohaku-source.pth")))return true;
            }catch(IOException){return true;}
        }
        if(!File.Exists(Path.Combine(folder,@"Scripts\python.exe")))
            return Directory.Exists(folder)||File.Exists(Path.Combine(root,@".km\current.txt"));
        return new[]{@"torch\__init__.py",@"torch\lib\torch_cuda.dll",@"transformers\__init__.py",
               @"triton\__init__.py",@"PIL\Image.py",@"lycoris\__init__.py",@"kohakuengine\__init__.py",
               @"safetensors\__init__.py"}.Any(n=>!File.Exists(Path.Combine(site,n)));
    }
    static void ConfigureChild(ProcessStartInfo si,bool setup){
        var env=si.EnvironmentVariables;
        foreach(var key in new[]{"PYTHONHOME","PYTHONPATH","VIRTUAL_ENV","KM_PAUSE_FILE","KM_PAUSE_RESULT","KM_RESUME_FILE"})
            env.Remove(key);
        env["PYTHONNOUSERSITE"]="1";
        if(!setup){
            env["PYTHONPATH"]=Path.Combine(root,"src");
            env["VIRTUAL_ENV"]=RuntimeFolder();
            env["PATH"]=Path.GetDirectoryName(python)+";"+env["PATH"];
        }
        var cuda=LocalChoice("cuda.txt","cuda-13-[0-9a-f]{10}");
        if(cuda!=null&&File.Exists(Path.Combine(cuda,@"bin\nvcc.exe"))){
            env["CUDA_PATH"]=env["CUDA_HOME"]=cuda;
            env["PATH"]=String.Join(";",new[]{"bin",@"bin\x64",@"nvvm\bin",@"nvvm\bin\x64"}.Select(n=>Path.Combine(cuda,n)))+";"+env["PATH"];
        }
    }
    async Task<bool> BrowserReady(){
        bool ready;
        try{ready=!String.IsNullOrEmpty(CoreWebView2Environment.GetAvailableBrowserVersionString());}
        catch(WebView2RuntimeNotFoundException){ready=false;}
        if(ready)return true;
        if(MessageBox.Show("缺少 Microsoft Edge WebView2，是否下载并打开微软安装向导？安装完成后重新打开琥珀炉即可。","琥珀炉",MessageBoxButtons.YesNo,MessageBoxIcon.Information)!=DialogResult.Yes)
            return false;
        var message=await MicrosoftSetup.Start("webview",root,(a,b,c,d)=>{},CancellationToken.None);
        MessageBox.Show(message,Text);
        return false;
    }
    async Task<object> SetupTask(int id,Dict q){
        var task=Str(q,"task");
        if(Str(q,"action")=="setupInspect")return await Engine(id,q,true);
        if(task!="repair"&&task!="vc"&&task!="vs")return await Engine(id,q,true);
        Directory.CreateDirectory(StatePath);
        using(var mutex=new FileStream(Path.Combine(StatePath,"task.lock"), FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.ReadWrite))
        using(var cancel=new CancellationTokenSource()){
            try{mutex.Lock(0,1);}catch(IOException){throw new Exception("另一个窗口正在执行任务，请稍后重试。");}
            installerCancel=cancel;
            try{
                if(task=="repair"){
                    Reply(id,update:new{progress="正在核对并修复程序文件",stage="repair"});
                    var n=await Task.Run(()=>Program.SyncContent(true,cancel.Token));
                    if(n<0)throw new Exception("开发版没有内置修复副本，请打开完整包中的启动器。");
                    return new{ok=true,refresh=true,message=n==0?"程序文件全部通过校验。":"已修复 "+n+" 个程序文件，修改过的文件已备份到 .km/backups。请重新启动。"};
                }
                var sync=SynchronizationContext.Current;
                var text=await MicrosoftSetup.Start(task,root,(title,stage,done,total)=>{
                    sync.Post(_=>{
                        if(installerCancel!=cancel)return;
                        if(stage=="external")installingExternal=true;
                        Reply(id,update:new{progress=title,stage,done,total});
                    },null);
                },cancel.Token);
                return new{ok=true,message=text,refresh=false};
            }catch(OperationCanceledException){throw new Exception("已取消安装。");}
            finally{installerCancel=null;mutex.Unlock(0,1);}
        }
    }
}
