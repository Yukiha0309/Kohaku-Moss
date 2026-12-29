using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Diagnostics;
using System.Drawing;
using System.Collections.Generic;
using System.Windows.Forms;
using System.Threading.Tasks;
using System.Globalization;
using Microsoft.Web.WebView2.Core;
using Dict=System.Collections.Generic.Dictionary<string,object>;

partial class Window {
    static readonly UTF8Encoding Utf8=new UTF8Encoding(false);
    Process test;
    void Cancel(){
        if(pausePending||installingExternal)return;
        if(installerCancel!=null){installerCancel.Cancel();return;}
        if(job!=""&&current!="gpu"&&current!="formats"){
            var dir=Directory.CreateDirectory(Path.Combine(root,@"runs\.kohaku2"));
            File.WriteAllText(Path.Combine(dir.FullName,job+".stop"),"stop");
        }
        if(test!=null)try{test.Kill();}catch{}
    }
    static ProcessStartInfo Info(string exe,string args,string cwd){
        var i=new ProcessStartInfo(exe,args){WorkingDirectory=cwd,CreateNoWindow=true,UseShellExecute=false,RedirectStandardOutput=true,RedirectStandardError=true,StandardOutputEncoding=Utf8,StandardErrorEncoding=Utf8};
        i.EnvironmentVariables["PYTHONUTF8"]="1";i.EnvironmentVariables["PYTHONIOENCODING"]="utf-8";
        i.EnvironmentVariables["CUDA_DEVICE_ORDER"]="PCI_BUS_ID";
        return i;
    }
    async Task<object> Engine(int id,Dict req,bool setup=false){
        var si=setup?Info(BootstrapPython,"-I -S -B -u -X utf8 launcher/setup_engine.py",root):
            Info(python,"-B -u -X utf8 launcher/bridge.py",root);
        ConfigureChild(si,setup);
        si.RedirectStandardInput=true;
        using(var p=Process.Start(si)){
            var err=p.StandardError.ReadToEndAsync();
            var input=Utf8.GetBytes(Json().Serialize(req)+"\n");
            await p.StandardInput.BaseStream.WriteAsync(input,0,input.Length);
            p.StandardInput.Close();
            string line,problem=null;object result=null;
            while((line=await p.StandardOutput.ReadLineAsync())!=null){
                if(!line.StartsWith("@KM"))continue;
                Dict msg=Json().Deserialize<Dict>(line.Substring(3));
                if(msg.ContainsKey("progress")){
                    if(Str(req,"job")==job && job!="" && (current=="train"||current=="resume"))
                        canPause=Str(msg,"stage")=="train"&&msg.ContainsKey("canPause")&&true.Equals(msg["canPause"]);
                    Reply(id,update:msg);
                }
                if(msg.ContainsKey("error"))problem=Str(msg,"error");
                if(msg.ContainsKey("result"))result=msg["result"];
            }
            var stderr=await err; await Task.Run(()=>p.WaitForExit());
            if(problem!=null)throw new Exception(problem);
            if(p.ExitCode!=0||result==null)throw new Exception("训练环境未就绪。"+stderr.Substring(Math.Max(0,stderr.Length-550)));
            return result;
        }
    }
    async Task<string> Exec(string path,string args,bool cancellable=false){
        using(var p=Process.Start(Info(path,args,bin))){
            if(cancellable)test=p;
            try{
                var read=p.StandardOutput.ReadToEndAsync();var err=p.StandardError.ReadToEndAsync();
                if(!await Task.Run(()=>p.WaitForExit(cancellable?60000:6000))){p.Kill();throw new Exception("显卡响应超时");}
                string value=await read;string errors=await err;
                if(p.ExitCode!=0)throw new Exception("显卡测试未完成，请确认 NVIDIA 驱动及 CUDA 兼容性。 "+errors.Trim());
                return value.Trim();
            }finally{if(cancellable)test=null;}
        }
    }
    async Task<List<Dict>> Hardware(){
        var items=new List<Dict>();
        var smi=Path.Combine(Environment.SystemDirectory,"nvidia-smi.exe");
        if(!File.Exists(smi))smi=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),@"NVIDIA Corporation\NVSMI\nvidia-smi.exe");
        if(File.Exists(smi))try{
            string raw=await Exec(smi,"--query-gpu=index,name,driver_version,memory.total,memory.used,temperature.gpu,utilization.gpu --format=csv,noheader,nounits");
            foreach(var line in raw.Split('\n')){
                string[] t=line.Split(',').Select(x=>x.Trim()).ToArray();
                if(t.Length>=7)items.Add(new Dict{{"index",t[0]},{"name",t[1]},{"driver",t[2]},{"total",t[3]},{"used",t[4]},{"temp",t[5]},{"load",t[6]}});
            }
        }catch{}
        if(items.Count==0&&File.Exists(Path.Combine(Environment.SystemDirectory,"nvcuda.dll")))try{
            foreach(var line in (await Exec(Path.Combine(bin,"probe.exe"),"")).Split('\n')){
                var t=line.Trim().Split('|');if(t.Length==3)items.Add(new Dict{{"index",t[0]},{"name",t[1]},{"total",t[2]}});
            }
        }catch{}
        return items;
    }
    async Task<object> Probe(int id,int idx) {
        var hw=(await Hardware()).FirstOrDefault(x=>Int(x,"index")==idx);
        if(hw==null)throw new Exception("未检测到对应的 NVIDIA 显卡，请检查驱动和设备编号。");
        Reply(id,update:new {progress="预热并执行 7 轮计算与显存读写测试"});
        string[] lines=(await Exec(Path.Combine(bin,"probe.exe"),idx.ToString(),true)).Split('\n');
        var rows=lines.Select(x=>x.Trim().Split('|').Select(y=>double.Parse(y,CultureInfo.InvariantCulture)).ToArray()).ToArray();
        if(rows.Length!=2||rows.Any(x=>x.Length!=3||x[0]<=0))throw new Exception("结果不完整");
        return new {type="gpu",protocol="KM-GPU-1",model=hw["name"],driver=Str(hw,"driver"),memoryMiB=Int(hw,"total"),api="CUDA driver / FP16 WMMA FP32 accumulate + float4 stream 128 MiB",warmup=2,iterations=7,tf=rows[0],gb=rows[1],verified=true};
    }
    async Task<object> Formats(int id,int idx) {
        var hw=(await Hardware()).FirstOrDefault(x=>Int(x,"index")==idx);
        if(hw==null)throw new Exception("请检查 NVIDIA 驱动和显卡。");
        Reply(id,update:new {progress="正在测量张量核心指令并对照浮点参考值"});
        var raw=await Exec(Path.Combine(bin,"probe.exe"),idx.ToString()+" formats",true);
        var rows=new List<object>();
        foreach(var line in raw.Split('\n')){
            var fields=line.Trim().Split('|');
            int code=int.Parse(fields[0]);
            double rate=double.Parse(fields[1],CultureInfo.InvariantCulture);
            double error=double.Parse(fields[2],CultureInfo.InvariantCulture);
            if(!(rate>0&&error>=0&&error<=10)||code!=rows.Count+1)throw new Exception("数值校验失败。");
            rows.Add(new {label=new[]{"","BF16","INT8","FP8 E4M3"}[code],rate,error,unit=code==2?"TOPS":"TFLOPS"});
        }
        if(rows.Count<2)throw new Exception("此显卡需要 SM 80 或更新架构。");
        return new {type="formats",protocol="KM-MMA-1",model=hw["name"],driver=Str(hw,"driver"),memoryMiB=Int(hw,"total"),warmup=2,iterations=7,results=rows,errorUnit="relative L2 %",verified=true};
    }
    async void Message(object sender,CoreWebView2WebMessageReceivedEventArgs e){
        if(e.Source!=URL)return;
        int id=0;bool owner=false;
        try {
            Dict q=Json().Deserialize<Dict>(e.WebMessageAsJson);
            id=Int(q,"id");
            var act=Str(q,"action");var path=Str(q,"path");
            object result=true;
            switch(act){
                case "exit":Close();return;
                case "mini":WindowState=FormWindowState.Minimized;return;
                case "max":
                    MaximizedBounds=Screen.FromControl(this).WorkingArea;
                    WindowState=WindowState==FormWindowState.Maximized?FormWindowState.Normal:FormWindowState.Maximized;return;
                case "theme": BackColor=ColorTranslator.FromHtml(path=="dark"?"#19272c":"#e6eceb");break;
                case "env":result=new {installed=Installed,root,version=Application.ProductVersion,hardware=await Hardware(),setup=SetupAvailable,broken=RuntimeBroken(),watch=SetupAvailable&&File.Exists(BootstrapPython)&&File.Exists(Path.Combine(root,@"launcher\run_watch.py"))};break;
                case "hardware": result=await Hardware();break;
                case "browse":result=Picker.Choose(Handle,path);break;
                case "open":
                    if(!Path.IsPathRooted(path)||path.StartsWith(@"\\")||!Directory.Exists(path))throw new Exception("本地目录不存在。");
                    Process.Start(new ProcessStartInfo(Path.GetFullPath(path)){UseShellExecute=true,Verb="open"});break;
                case "export":
                    using(var dlg=new SaveFileDialog{Title="导出性能报告",Filter="JSON 文件|*.json",DefaultExt="json",FileName="Kohaku-"+DateTime.Now.ToString("yyyyMMdd-HHmmss")+".json"}){
                        if(dlg.ShowDialog(this)==DialogResult.OK){
                            if(!dlg.FileName.EndsWith(".json",StringComparison.OrdinalIgnoreCase))throw new Exception("请使用 JSON 格式。");
                            File.WriteAllText(dlg.FileName,Json().Serialize(q["report"]),Utf8);
                        }else result=false;
                    }break;
                case "pause":
                    if((current!="train"&&current!="resume")||job==""||!canPause||pausePending)
                        throw new Exception("当前阶段不能暂停，进入训练后再试。");
                    File.WriteAllText(Path.Combine(Directory.CreateDirectory(StatePath).FullName,job+".pause"),"pause");
                    pausePending=true; canPause=false; break;
                case "cancel": Cancel();break;
                default:
                    if(new[]{"gpu","formats","precision","plan","inspectData","splitData","validate","doctor","fill","audit","migrate","smoke","tune","train","resume","forgetPause","setup","workbenchUpdate"}.Contains(act)){
                        if(current!="")throw new Exception("已有任务进行中。");
                        owner=true; current=act;job=Guid.NewGuid().ToString("N");q["job"]=job;
                    }
                    if(act=="gpu")result=await Probe(id,Int(q,"gpu"));
                    else if(act=="formats")result=await Formats(id,Int(q,"gpu"));
                    else if(act=="setup"||act=="setupInspect")result=await SetupTask(id,q);
                    else if(act=="watchRun"&&SetupAvailable&&File.Exists(BootstrapPython))result=await Engine(id,q,true);
                    else if((act=="workbenchInfo"||act=="workbenchNotice"||act=="workbenchUpdate")&&!Installed&&SetupAvailable)result=await Engine(id,q,true);
                    else if(Installed)result=await Engine(id,q);
                    else throw new Exception("请先打开「安装与修复」补齐训练环境。");
                    break;
            }
            Reply(id,result);
        }catch(Exception ex){Reply(id,error:ex.Message);}
        finally{if(owner){
            if(job!=""&&(current=="train"||current=="resume"||current=="setup"))
                foreach(var name in new[]{".stop",".pause"})try{File.Delete(Path.Combine(StatePath,job+name));}catch{}
            canPause=pausePending=installingExternal=false;current=job="";if(closing)Close();
        }}
    }
}
