// Run: <launcher> --selftest <this file>. Writes shell-selftest.json and .png beside the app folder.
const fs = require("fs");
const path = require("path");

module.exports = async ({ app, win }) => {
  const out = process.env.AUTOAMV_SELFTEST_OUT || path.resolve(process.env.AUTOAMV_DATA, "..", "..", "..");
  const result = await win.webContents.executeJavaScript(`(async () => {
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    await sleep(2500);
    const session = await (await fetch("/api/session")).json();
    const jobs = (await (await fetch("/api/jobs")).json()).jobs || [];
    const job = jobs.find((j) => j.status === "succeeded");
    const v = document.createElement("video");
    const report = {
      authenticated: session.authenticated,
      rendered: document.getElementById("root").innerText.length,
      h264: v.canPlayType('video/mp4; codecs="avc1.640028"'),
      aac: v.canPlayType('audio/mp4; codecs="mp4a.40.2"'),
      node: typeof require,
    };
    report.fonts = (await document.fonts.load('16px "Noto Sans TC"', "字幕")).length;
    try { await fetch("https://example.com/"); report.externalBlocked = false; } catch { report.externalBlocked = true; }
    if (job) {
      v.src = "/api/jobs/" + job.id + "/download";
      v.muted = false; v.volume = 0.01;
      document.body.appendChild(v);
      await Promise.race([v.play(), sleep(10000)]);
      await sleep(2000);
      report.playback = { time: v.currentTime, width: v.videoWidth, audioBytes: v.webkitAudioDecodedByteCount,
                          videoBytes: v.webkitVideoDecodedByteCount, error: v.error && v.error.code };
      v.pause(); v.remove();
    }
    return report;
  })()`, true);
  result.electron = process.versions.electron;
  result.chrome = process.versions.chrome;
  result.userData = app.getPath("userData");
  result.processes = app.getAppMetrics().map((m) => ({ type: m.type, sandboxed: m.sandboxed, integrity: m.integrityLevel }));
  if (process.platform === "linux") {
    const renderer = app.getAppMetrics().find((m) => m.type === "Tab");
    if (renderer) {
      const status = fs.readFileSync(`/proc/${renderer.pid}/status`, "utf8");
      result.seccomp = (status.match(/Seccomp:\s*(\d)/) || [])[1];
      result.nspid = (status.match(/NSpid:\s*(.*)/) || [])[1];
    }
  }
  const image = await win.webContents.capturePage();
  fs.writeFileSync(path.join(out, "shell-selftest.png"), image.toPNG());
  fs.writeFileSync(path.join(out, "shell-selftest.json"), JSON.stringify(result, null, 2));
  win.close();
};
