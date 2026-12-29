using System;
using System.IO;
using System.Drawing;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;
using Dict=System.Collections.Generic.Dictionary<string,object>;

[assembly:AssemblyTitle("琥珀炉 · Kohaku Moss")]
[assembly:AssemblyProduct("Kohaku Moss")]
[assembly:AssemblyVersion("2.3.0.0")]
[assembly:AssemblyFileVersion("2.3.0.0")]

static partial class Program {
    public static string Root=AppDomain.CurrentDomain.BaseDirectory;
    public static string Bin=Path.Combine(Root,@"launcher\bin");
    [DllImport("user32.dll")] static extern bool SetProcessDpiAwarenessContext(IntPtr ctx);
    [STAThread]
    static void Main(string[] args) {
        AppDomain.CurrentDomain.AssemblyResolve+=(o,a)=>{
            var n=new AssemblyName(a.Name).Name;
            return n=="Microsoft.Web.WebView2.Core" || n=="Microsoft.Web.WebView2.WinForms" ?
                Assembly.LoadFrom(Path.Combine(Bin,n+".dll")):null;
        };
        try { SetProcessDpiAwarenessContext(new IntPtr(-4)); } catch {}
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        try {
            bool repair=Array.IndexOf(args,"--repair")>=0;
#if !QA
            if(!repair && (Control.ModifierKeys&Keys.Shift)!=0)
                repair=MessageBox.Show("启动前离线修复程序文件？将先备份改动，保留训练数据和模型。","Kohaku Moss",MessageBoxButtons.YesNo,MessageBoxIcon.Question)==DialogResult.Yes;
#endif
            if(repair)RepairAtStartup();
            else SyncContent(false);
            Launch();
        } catch(Exception ex){Report(ex,"启动失败，请完整解压到可写目录。若程序文件受损，可按住 Shift 启动并修复。");}
    }
    public static void Report(Exception ex,string msg){
#if QA
        var dir=Environment.GetEnvironmentVariable("KM_QA");
        if(!string.IsNullOrEmpty(dir)){File.AppendAllText(Path.Combine(dir,"qa.error"),ex.ToString());return;}
#endif
        MessageBox.Show(msg+"\n"+ex.Message,"Kohaku Moss");
    }
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    static void Launch(){Application.Run(new Window());}
}

partial class Window:Form {
    static string root=Program.Root, bin=Program.Bin;
    static string python=>Path.Combine(RuntimeFolder(),@"Scripts\python.exe");
    static bool Installed=>File.Exists(python)&&File.Exists(Path.Combine(root,@"scripts\train\moss.py"))&&File.Exists(Path.Combine(root,@"launcher\bridge.py")) && !RuntimeBroken();
    readonly WebView2 web=new WebView2();
    static string data=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"KohakuMoss2");
    const string URL="https://kohaku.local/index.html";
    string job="",current="";
    bool closing=false;
    static JavaScriptSerializer Json()=>new JavaScriptSerializer{MaxJsonLength=8000000};
    static string Str(Dict d,string k)=>d.ContainsKey(k)?Convert.ToString(d[k]):"";
    static int Int(Dict d,string k){int n;return int.TryParse(Str(d,k),out n)?n:0;}
    public Window(){
#if QA
        data=Path.Combine(data,"QA");
        ShowInTaskbar=false; Opacity=0;
#endif
        Text="琥珀炉   ·   Kohaku Moss";
        Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        StartPosition=FormStartPosition.CenterScreen;
        FormBorderStyle=FormBorderStyle.None;
        BackColor=Color.FromArgb(206,215,214);
        var area=Screen.PrimaryScreen.WorkingArea;
        float scale;
        using(var g=Graphics.FromHwnd(IntPtr.Zero)){scale=g.DpiX/96f;}
        Size=new Size(Math.Min(area.Width-24,(int)(1300*scale)),Math.Min(area.Height-24,(int)(850*scale)));
        MinimumSize=new Size(Math.Min(area.Width-24,(int)(900*scale)),Math.Min(area.Height-24,(int)(610*scale)));
        Padding=new Padding(3);
        web.Dock=DockStyle.Fill;
        web.DefaultBackgroundColor=Color.FromArgb(243,246,245);
        Controls.Add(web);
        Shown+=Initialize;
        FormClosing+=(s,e)=>{
            if(current!=""){
                e.Cancel=true;
                if(pausePending || installingExternal) return;
                if(!closing && MessageBox.Show(current=="train"||current=="resume"?"要停止当前训练并退出吗？停止不会新建断点。如需保留进度，请选「否」，回到训练页点击「暂停」。":"停止当前任务并退出？","琥珀炉",MessageBoxButtons.YesNo,MessageBoxIcon.Question,MessageBoxDefaultButton.Button2)==DialogResult.Yes){
                    closing=true;Cancel();
                }
            }
        };
        Resize+=(s,e)=>{Padding=new Padding(WindowState==FormWindowState.Maximized?0:3);};
    }
    protected override CreateParams CreateParams {
        get {var p=base.CreateParams;p.Style|=0x00020000|0x00010000|0x00080000;return p;}
    }
    protected override void WndProc(ref Message m) {
        base.WndProc(ref m);
        if(m.Msg==0x84 && WindowState==FormWindowState.Normal) {
            Point p=PointToClient(Cursor.Position);
            int x=p.X<12?-1:p.X>=Width-12?1:0,y=p.Y<12?-1:p.Y>=Height-12?1:0;
            int[] h={13,12,14,10,1,11,16,15,17};
            m.Result=(IntPtr)h[4+3*y+x];
        }
    }
    [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr hwnd,int attr,ref int val,int sz);
    async void Initialize(object sender,EventArgs args) {
        try{
            int round=2; DwmSetWindowAttribute(Handle,33,ref round,4);
            CoreWebView2Environment.SetLoaderDllFolderPath(bin);
            if (!await BrowserReady()) { Close(); return; }
            var env=await CoreWebView2Environment.CreateAsync(null,Path.Combine(data,"WebView"));
            await web.EnsureCoreWebView2Async(env);
            var c=web.CoreWebView2;
            c.Settings.AreDevToolsEnabled=false;
            c.Settings.AreDefaultContextMenusEnabled=false;
            c.Settings.AreBrowserAcceleratorKeysEnabled=false;
            c.Settings.IsStatusBarEnabled=false;
            c.Settings.IsZoomControlEnabled=false;
            c.Settings.IsNonClientRegionSupportEnabled=true;
            c.Settings.AreHostObjectsAllowed=false;
            c.NewWindowRequested+=(s,e)=>e.Handled=true;
            c.NavigationStarting+=(s,e)=>{if(e.Uri!=URL)e.Cancel=true;};
            c.PermissionRequested+=(s,e)=>e.State=CoreWebView2PermissionState.Deny;
            c.SetVirtualHostNameToFolderMapping("kohaku.local",Path.Combine(root,@"launcher\web"),CoreWebView2HostResourceAccessKind.Deny);
            c.WebMessageReceived+=Message;
            c.Navigate(URL);
#if QA
            await Checks();
#endif
        }catch(Exception ex){Program.Report(ex,"请确认已完整解压，并安装 Microsoft Edge WebView2 Runtime。");Close();}
    }
    void Reply(int id,object result=null,string error=null,object update=null){
        if(!IsDisposed&&web.CoreWebView2!=null)web.CoreWebView2.PostWebMessageAsJson(Json().Serialize(new {id,result,error,update}));
    }
#if QA
    async Task Checks(){
        string dir=Environment.GetEnvironmentVariable("KM_QA");
        if(string.IsNullOrEmpty(dir))return;
        var c=web.CoreWebView2;
        for(int i=0;i<70;i++){await Task.Delay(200);if(await c.ExecuteScriptAsync("!!window.ready")=="true")break;}
        foreach(var line in File.ReadAllLines(Path.Combine(dir,"actions.txt"))){
            var args=line.Split(new[]{'|'},2);
            if(args[0]=="size"){var t=args[1].Split(',');Size=new Size(int.Parse(t[0]),int.Parse(t[1]));continue;}
            if(args[0]=="delay"){await Task.Delay(int.Parse(args[1]));continue;}
            if(args[0]=="waitfor"){
                int count=0;
                while((await c.ExecuteScriptAsync(args[1]))!="true"){
                    if(++count>900)throw new TimeoutException(args[1]);
                    await Task.Delay(300);
                }
                continue;
            }
            var response=await c.ExecuteScriptAsync(args[1]);
            File.AppendAllText(Path.Combine(dir,"qa.log"),line+" "+response+"\n");
            await Task.Delay(550);
            using(var f=File.Create(Path.Combine(dir,args[0]+".png")))await c.CapturePreviewAsync(CoreWebView2CapturePreviewImageFormat.Png,f);
        }
        Close();
    }
#endif
}
