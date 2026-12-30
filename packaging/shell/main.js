// Prototype window shell. The backend passes its address and a one-time token.
const { app, BrowserWindow, Menu, session, shell } = require("electron");
const { spawn } = require("child_process");
const fs = require("fs");
const path = require("path");

const url = process.env.AUTOAMV_URL || "";
const token = process.env.AUTOAMV_TOKEN || "";
const data = process.env.AUTOAMV_DATA || "";
delete process.env.AUTOAMV_TOKEN;

if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(url) || !data) {
  console.error("Start this window through AutoAMV.");
  process.exit(2);
}

for (const [name, folder] of [["userData", "profile"], ["sessionData", "profile"], ["crashDumps", "crashes"]]) {
  const target = path.join(data, folder);
  fs.mkdirSync(target, { recursive: true });
  app.setPath(name, target);
}
app.setAppLogsPath(path.join(data, "logs"));
app.commandLine.appendSwitch("disable-background-networking");
app.commandLine.appendSwitch("disable-component-update");
app.commandLine.appendSwitch("no-pings");

const isLocal = (target) => {
  try {
    return new URL(target).origin === url;
  } catch {
    return false;
  }
};

function openExternal(target) {
  if (!/^https?:\/\//i.test(target)) return;
  if (process.platform !== "linux") {
    shell.openExternal(target);
    return;
  }
  // Give the system browser its normal folders back.
  const env = { ...process.env };
  for (const key of ["XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"]) {
    const original = env[`AUTOAMV_HOST_${key}`];
    if (original) env[key] = original;
    else delete env[key];
  }
  for (const key of Object.keys(env)) if (key.startsWith("AUTOAMV_")) delete env[key];
  delete env.GSETTINGS_BACKEND;
  delete env.TEMP;
  delete env.TMP;
  delete env.TMPDIR;
  const child = spawn("xdg-open", [target], { env, detached: true, stdio: "ignore" });
  child.on("error", () => {});
  child.unref();
}

app.whenReady().then(async () => {
  Menu.setApplicationMenu(null);
  const ses = session.defaultSession;
  ses.setSpellCheckerEnabled(false);
  ses.setPermissionRequestHandler((_wc, permission, done) =>
    done(["clipboard-sanitized-write", "fullscreen"].includes(permission)));
  ses.webRequest.onBeforeRequest((details, done) => {
    const local = isLocal(details.url) || /^(blob|data|devtools|chrome-extension):/.test(details.url);
    done({ cancel: !local });
  });
  if (token) {
    await ses.cookies.set({ url, name: "amv_session", value: token, path: "/", httpOnly: true, sameSite: "strict" });
  }

  const win = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 960,
    minHeight: 600,
    title: "自動剪歌姬",
    backgroundColor: "#111318",
    autoHideMenuBar: true,
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, spellcheck: false },
  });
  win.webContents.setWindowOpenHandler(({ url: target }) => {
    if (isLocal(target)) win.webContents.downloadURL(target);
    else openExternal(target);
    return { action: "deny" };
  });
  win.webContents.on("will-navigate", (event, target) => {
    if (!isLocal(target)) {
      event.preventDefault();
      openExternal(target);
    }
  });
  // Without a handler Electron silently ignores beforeunload prompts.
  win.webContents.on("will-prevent-unload", (event) => {
    const { dialog } = require("electron");
    const choice = dialog.showMessageBoxSync(win, {
      type: "question",
      buttons: ["離開", "留下"],
      defaultId: 1,
      cancelId: 1,
      message: "還有尚未儲存的變更，確定要離開嗎？",
    });
    if (choice === 0) event.preventDefault();
  });
  win.webContents.on("render-process-gone", (_event, details) => {
    if (details.reason === "clean-exit") return;
    console.error(`WindowCrashError: renderer ${details.reason} (${details.exitCode})`);
    app.exit(3);
  });
  win.webContents.on("before-input-event", (_event, input) => {
    if (input.type === "keyDown" && input.key === "F5") win.webContents.reload();
  });

  // A second launch asks the running window to come forward.
  process.stdin.on("data", (chunk) => {
    if (!String(chunk).includes("focus") || win.isDestroyed()) return;
    if (win.isMinimized()) win.restore();
    win.show();
    win.moveTop();
    win.focus();
  });
  process.stdin.on("error", () => {});
  if (process.stdin.unref) process.stdin.unref();
  win.webContents.on("will-redirect", (event, target) => {
    if (!isLocal(target)) event.preventDefault();
  });

  const parent = process.ppid;
  setInterval(() => {
    try {
      process.kill(parent, 0);
    } catch {
      app.exit(1);
    }
  }, 2000).unref();

  await win.loadURL(url + "/");
  // Tells the launcher that it may close its progress window.
  try {
    fs.writeSync(1, "@autoamv opened\n");
  } catch {}
  // <dev-only> Removed from release builds.
  const selftest = process.argv.find((arg) => arg.startsWith("--selftest="));
  if (selftest) {
    require(selftest.slice("--selftest=".length))({ app, win, url }).catch((error) => {
      console.error(error);
      app.exit(1);
    });
  }
  // </dev-only>
});

app.on("window-all-closed", () => app.quit());
