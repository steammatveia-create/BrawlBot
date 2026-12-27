// Read the public player page in an isolated WebView2, without opening the default browser.
using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

class ProfilePage
{
    [STAThread]
    static int Main(string[] args)
    {
        if (args.Length != 1 || !Regex.IsMatch(args[0], @"\A[0289PYLQGRJCUV]{3,14}\z")) return 2;
        Console.OutputEncoding = new UTF8Encoding(false);
        int code = 1;
        using (var form = new Form())
        using (var view = new WebView2())
        {
            form.ClientSize = new System.Drawing.Size(1100, 900);
            view.Dock = DockStyle.Fill;
            form.Controls.Add(view);
            var handle = form.Handle;
            var child = view.Handle;
            form.BeginInvoke(new Action(async () => {
                try { code = await Read(view, args[0]); }
                catch (Exception ex) { Console.Error.WriteLine(ex.GetType().Name); }
                finally { Application.ExitThread(); }
            }));
            Application.Run();
        }
        return code;
    }

    static async Task<int> Read(WebView2 view, string tag)
    {
        string url = "https://brawlstats.net/player/" + tag;
        string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                                  "BrawlBot", "ProfileView");
        var env = await CoreWebView2Environment.CreateAsync(null, dir);
        await view.EnsureCoreWebView2Async(env);
        var page = view.CoreWebView2;
        page.Settings.AreHostObjectsAllowed = false;
        page.Settings.IsWebMessageEnabled = false;
        page.Settings.AreDefaultScriptDialogsEnabled = false;
        page.Settings.IsPasswordAutosaveEnabled = false;
        page.Settings.IsGeneralAutofillEnabled = false;
        page.NewWindowRequested += (s, e) => e.Handled = true;
        page.DownloadStarting += (s, e) => e.Cancel = true;
        page.PermissionRequested += (s, e) => e.State = CoreWebView2PermissionState.Deny;
        page.NavigationStarting += (s, e) => { if (e.Uri.TrimEnd('/') != url) e.Cancel = true; };
        page.Navigate(url);
        var timer = Stopwatch.StartNew();
        while (timer.ElapsedMilliseconds < 12000)
        {
            await Task.Delay(500);
            if (page.Source.TrimEnd('/') != url) continue;
            var data = await page.ExecuteScriptAsync(@"(() => {
              if (!document.body) return null;
              const text = document.body.innerText;
              const tag = text.match(/^#[0289PYLQGRJCUV]{3,14}\b/m);
              const total = text.match(/\bTROPHIES\s*([0-9,]+)/i);
              const count = text.match(/\bUNLOCKED\s*(\d+)\s*\//i);
              if (!tag || !total || !count) return null;
              const brawlers = [];
              for (const link of document.links) {
                if (!link.pathname.startsWith('/brawlers/') || link.dataset.track) continue;
                const label = link.innerText;
                const score = label.match(/🏆\s*([0-9.,]+[KM]?)/i);
                const power = label.match(/\bP(\d{1,2})\b/);
                const img = link.querySelector('img');
                const id = img && img.src.match(/\/(1600\d{4})\.png/);
                if (!score || !power || !id) continue;
                const p = label.match(/Prestige\s+(\d+)/i);
                const title = Array.from(link.parentElement.querySelectorAll('[title]'))
                  .map(el=>el.title).find(t=>/^\d+ troph(?:y|ies) to Prestige \d+$/i.test(t));
                brawlers.push({id:Number(id[1]), name:label.split('\n')[0].trim(), power:Number(power[1]),
                               display:score[1], prestige:p ? Number(p[1]) : 0, progress:title || ''});
              }
              if (brawlers.length < 1 || brawlers.length > Number(count[1])) return null;
              return {tag:tag[0], trophies:Number(total[1].replace(/,/g,'')), count:Number(count[1]), brawlers};
            })()");
            if (!String.IsNullOrEmpty(data) && data != "null") {
                Console.WriteLine(data);
                return 0;
            }
        }
        Console.Error.WriteLine("No complete profile");
        return 3;
    }
}
