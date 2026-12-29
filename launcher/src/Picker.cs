using System;
using System.IO;
using System.Runtime.InteropServices;
static class Picker {
    [ComImport,Guid("DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7")] class Open{}
    [ComImport,Guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface Item {
        void Bind();void Parent();void DisplayName(uint flags,[MarshalAs(UnmanagedType.LPWStr)]out string value);
    }
    [ComImport,Guid("42F85136-DB7E-439C-85F1-E4075D135FC8"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface Dialog {
        [PreserveSig]int Show(IntPtr owner);
        void Types();void SetIndex();void GetIndex();void Advise();void Unadvise();
        void Options(uint options);void GetOptions(out uint options);void DefaultFolder();
        void SetFolder(Item folder);void GetFolder();void Selection();void Filename();void GetFilename();
        void Title([MarshalAs(UnmanagedType.LPWStr)]string s);void OkLabel();void NameLabel();void GetResult(out Item item);
    }
    [DllImport("shell32.dll",CharSet=CharSet.Unicode,PreserveSig=false)]
    static extern void SHCreateItemFromParsingName(string path,IntPtr ctx,ref Guid guid,out Item item);
    public static string Choose(IntPtr owner,string path){
        Dialog d=(Dialog)new Open();
        try{
            uint flags;d.GetOptions(out flags);d.Options(flags|0x20|0x40|0x800|0x8);d.Title("选择本地文件夹");
            if(!string.IsNullOrEmpty(path)&&Directory.Exists(path)){
                Guid g=typeof(Item).GUID;Item start;SHCreateItemFromParsingName(Path.GetFullPath(path),IntPtr.Zero,ref g,out start);
                d.SetFolder(start);Marshal.ReleaseComObject(start);
            }
            if(d.Show(owner)!=0)return "";
            Item folder;d.GetResult(out folder);string v;folder.DisplayName(0x80058000,out v);Marshal.ReleaseComObject(folder);return v;
        }finally{Marshal.ReleaseComObject(d);}
    }
}
