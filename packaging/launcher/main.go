// Command launcher checks the machine, installs components and supervises the backend.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// A variable only so that update tests can build an older launcher.
var version = "1.5.0"

// restartCode tells the launcher that the backend wants to be started again.
const restartCode = 75

// Set at build time with -ldflags "-X main.defaultSource=... -X main.publicKeys=...".
var (
	defaultSource string
	publicKeys    string
)

type UI struct {
	console, allocated, quiet, yes bool
	input                          *bufio.Reader
	reports                        bool
}

func (u *UI) say(text string) {
	if u.console {
		fmt.Fprintln(os.Stderr, text)
	}
}

// finishProgress reports success and keeps an owned progress window until the application opens.
func (u *UI) finishProgress(text string) {
	if u.ownsProgress() {
		u.progress(text + "，正在開啟自動剪歌姬…")
		return
	}
	u.say(text + "。")
	u.hideProgress()
}

func (u *UI) notify(text string, failure bool) {
	u.say(text)
	if !u.quiet && u.hasDialog() {
		u.dialog(text, failure)
	}
}

func (u *UI) terminal() bool {
	info, err := os.Stdin.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

func (u *UI) ask(prompt string) (string, bool) {
	if u.input == nil {
		u.input = bufio.NewReader(os.Stdin)
	}
	fmt.Fprint(os.Stderr, prompt)
	line, err := u.input.ReadString('\n')
	return strings.TrimSpace(line), err == nil
}

type Report struct {
	CheckedAt  string     `json:"checked_at"`
	Launcher   string     `json:"launcher"`
	Hardware   Hardware   `json:"hardware"`
	Assessment Assessment `json:"assessment"`
	Seen       bool       `json:"seen"`
}

func main() {
	ui := &UI{console: attachOutput()}
	code, err := run(ui)
	ui.hideProgress()
	if err != nil {
		ui.notify(err.Error(), true)
		code = 1
	}
	os.Exit(code)
}

func ready(home string) (Current, bool) {
	var c Current
	if readJSON(filepath.Join(home, "state", "current.json"), &c) != nil {
		return c, false
	}
	root := storageRoot(home)
	for kind, id := range map[string]string{"app": c.App, "runtime": c.Runtime, "tools": c.Tools} {
		if !safeID.MatchString(id) {
			return c, false
		}
		if _, err := os.Stat(filepath.Join(root, "components", kind, id)); err != nil {
			return c, false
		}
	}
	return c, true
}

// inspect measures the machine for a given storage folder.
func inspect(home, root string) Hardware {
	data := filepath.Join(root, "userdata")
	if samePath(root, storageRoot(home)) {
		data = location(home, "userdata")
	}
	return detect(root, data)
}

func reply(v any) (int, error) {
	b, _ := json.Marshal(v)
	fmt.Println(string(b))
	return 0, nil
}

func run(ui *UI) (int, error) {
	flags := flag.NewFlagSet("autoamv", flag.ContinueOnError)
	flags.SetOutput(os.Stderr)
	check := flags.Bool("check", false, "只檢測這台電腦並輸出 JSON")
	headless := flags.Bool("headless", false, "不開視窗，改為印出進入網址")
	yes := flags.Bool("yes", false, "略過首次啟動的詢問，直接下載")
	source := flags.String("source", defaultSource, sourceHelp)
	choice := flags.String("runtime", "", "指定下載 cpu 或 cuda 版")
	storage := flags.String("storage", "", "指定檔案存放位置，既有檔案會一併搬移")
	port := flags.Int("port", 0, "本機連接埠")
	threads := flags.Int("cpu-threads", 0, "分析執行緒數上限")
	dev := devFlags(flags)
	pick := flags.Bool("pick-folder", false, "")
	probe := flags.String("probe-storage", "", "")
	reportTo := flags.String("report-url", "", "")
	showVersion := flags.Bool("version", false, "顯示啟動程式版本")
	if err := flags.Parse(os.Args[1:]); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0, nil
		}
		return 2, err
	}
	if *showVersion {
		fmt.Println(version)
		return 0, nil
	}
	handed := os.Getenv(handoffEnv)
	os.Unsetenv(handoffEnv)
	ui.yes, ui.quiet = *yes, *headless || *check || dev.selftest != ""
	if err := checkSource(*source); err != nil {
		return 2, err
	}

	exe, err := os.Executable()
	if err != nil {
		return 1, err
	}
	if real, err := filepath.EvalSymlinks(exe); err == nil {
		exe = real
	}
	home := filepath.Dir(exe)
	state := filepath.Join(home, "state")

	// Helpers for the settings page of the running backend.
	if *pick {
		return reply(map[string]string{"path": pickFolder()})
	}
	if *probe != "" {
		target, err := chooseStorage(home, *probe)
		if err != nil {
			return reply(map[string]string{"error": err.Error()})
		}
		return reply(map[string]any{"path": target, "free": diskAt(existing(target)).Free})
	}

	root := storageRoot(home)
	if *check {
		if *storage != "" {
			if root, err = chooseStorage(home, absolute(*storage)); err != nil {
				return 1, err
			}
		}
		hw := inspect(home, root)
		a := assess(hw, 0)
		b, _ := json.MarshalIndent(Report{CheckedAt: time.Now().UTC().Format(time.RFC3339), Launcher: version, Hardware: hw, Assessment: a}, "", "  ")
		if ui.console {
			fmt.Println(string(b))
		} else {
			ui.dialog(summary(hw, a)+"建議："+runtimeLabel(a.Runtime), false)
		}
		return 0, nil
	}

	hw := inspect(home, root)
	// Problems with the storage folder can be solved by choosing another one.
	machine := hw
	machine.Disk = DiskInfo{Writable: true, Free: 1 << 50}
	machine.DataDisk = machine.Disk
	if a := assess(machine, 0); a.Level == levelBlock {
		return 1, errors.New("這台電腦目前無法執行自動剪歌姬。\n\n" + summary(hw, a))
	}
	if err := os.MkdirAll(state, 0o755); err != nil || !writable(state) {
		return 1, errors.New("無法寫入程式所在的資料夾。請把程式移到有寫入權限的位置，不要放在 Program Files 或壓縮檔內。")
	}
	focus := filepath.Join(state, "focus.request")
	lock, err := lockFile(filepath.Join(state, "launcher.lock"))
	if err != nil {
		if *storage != "" {
			return 1, errors.New("請先關閉自動剪歌姬，再變更存放位置。")
		}
		allowFocus()
		os.WriteFile(focus, nil, 0o644)
		ui.say("自動剪歌姬已經在執行中。")
		if *headless {
			return 1, nil
		}
		return 0, nil
	}
	defer lock.Close()
	os.Remove(focus)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	builtin := reportEndpoint(reportURL, defaultSource, *reportTo)
	endpoint := builtin
	releases := feedRoot(*source)
	var feed *Feed
	if releases != nil {
		feed = cachedFeed(releases, home)
		endpoint = feedEndpoint(feed, releases, builtin, *reportTo)
	}
	reporterFor := func(url string) *reporter {
		r := newReporter(home, url)
		if r != nil {
			r.hw = hw
		}
		return r
	}
	reports := reporterFor(endpoint)
	ui.reports = reports.enabled()
	if err := recoverMove(home); err != nil {
		reports.failure("StorageError", "recover move", err, Current{})
		return 1, err
	}
	trial, err := recoverUpdate(home, exe, handed)
	if err != nil {
		reports.failure("UpdateError", "recover update", err, Current{})
		return 1, err
	}
	// pass gives way to the launcher that was just put in place.
	pass := func(j *updateJournal) (int, error) {
		ui.hideProgress()
		lock.Close()
		code, err := handoff(exe, j.Handoff, *headless)
		if err == nil {
			return code, nil
		}
		if j.Kind == "launcher" {
			s := loadUpdates(home)
			s.Skipped, s.Wanted = s.Wanted, ""
			s.note("failed", "新的啟動程式無法執行，繼續使用原本的版本。")
			s.save(home)
			if rerr := restoreLauncher(home, exe); rerr != nil {
				return 1, rerr
			}
		} else if rerr := undoUpdate(home, exe, j, "的啟動程式無法執行", false); rerr != nil {
			return 1, rerr
		}
		return 1, errors.New("新的啟動程式無法執行，已還原原本的版本。請重新開啟自動剪歌姬。")
	}
	if *storage != "" && trial == nil {
		target, err := chooseStorage(home, absolute(*storage))
		if err != nil {
			return 1, err
		}
		ui.showProgress()
		err = setStorage(ctx, home, target, ui)
		ui.hideProgress()
		if err != nil {
			return 1, err
		}
		ui.say("檔案存放位置：" + target)
	}

	for {
		if trial == nil {
			applyRequest(ctx, home, ui)
		}
		reports = reporterFor(endpoint)
		if err := recoverMove(home); err != nil {
			return 1, err
		}
		if ctx.Err() != nil {
			return 0, nil
		}
		root := storageRoot(home)
		if !samePath(root, home) && !exists(root) {
			return 1, fmt.Errorf("找不到檔案存放位置：%s\n\n請接回該磁碟後再試一次。若資料夾已移到別處，請用 --storage 指定新位置。", root)
		}
		hw = inspect(home, root)
		if reports != nil {
			reports.hw = hw
		}
		a := assess(hw, 0)
		report := Report{CheckedAt: time.Now().UTC().Format(time.RFC3339), Launcher: version, Hardware: hw, Assessment: a}

		var previous Report
		reportFile := filepath.Join(state, "hardware.json")
		readJSON(reportFile, &previous)
		report.Seen = previous.Seen

		cur, ok := ready(home)
		if !ok {
			if *source == "" {
				return 1, errors.New("找不到程式元件，也沒有設定下載來源。請重新下載完整的程式。")
			}
			src, err := newSource(*source, publicKeys)
			if err != nil {
				return 1, err
			}
			m, err := src.manifest(ctx)
			if err != nil {
				if ctx.Err() == nil {
					reports.failure("ManifestError", "manifest", err, Current{})
				}
				return 1, err
			}
			if releases != nil {
				quick, cancel := context.WithTimeout(ctx, 8*time.Second)
				if f, err := fetchFeed(quick, releases, home); err == nil {
					feed = f
					endpoint = feedEndpoint(feed, releases, builtin, *reportTo)
					reports = reporterFor(endpoint)
					ui.reports = reports.enabled()
					src, m = newestForInstall(quick, releases, feed, src, m)
				}
				cancel()
			}
			report.Hardware.Network = "ok"
			want := a.Runtime
			switch *choice {
			case "":
			case "cpu":
				want = runtimeCPU
			case "cuda":
				if want != runtimeCUDA {
					return 1, errors.New("這台電腦不能使用 GPU 加速版：" + gpuProblem(hw))
				}
			default:
				return 1, errors.New("--runtime 只能是 cpu 或 cuda")
			}
			list, got, err := m.choose(want)
			if err != nil {
				reports.failure("ManifestError", "choose components", err, Current{App: m.Version})
				return 1, err
			}
			root, hw, a, err = planInstall(home, root, hw, list, got, ui)
			if err != nil {
				return 1, err
			}
			if root == "" {
				return 1, nil
			}
			if !samePath(root, storageRoot(home)) || !exists(locationsFile(home)) {
				if err := setStorage(ctx, home, root, ui); err != nil {
					return 1, err
				}
			}
			report.Hardware, report.Assessment = hw, a
			report.Hardware.Network = "ok"
			ui.showProgress()
			ui.progress(fmt.Sprintf("開始下載 %s，存放於 %s", runtimeLabel(got), root))
			err = install(ctx, src, home, location(home, "models"), list, ui)
			if err != nil {
				ui.hideProgress()
				if ctx.Err() != nil {
					return 0, nil
				}
				if reports != nil {
					reports = newReporter(home, reports.url)
					reports.hw = hw
					reports.failure("InstallError", "install", err, Current{App: m.Version, Runtime: list[0].ID})
				}
				return 1, err
			}
			report.Seen = true
			if cur, ok = ready(home); !ok {
				return 1, errors.New("安裝後找不到程式元件")
			}
			if releases != nil {
				recordInstall(home, m, cur)
				if !ui.quiet {
					s := loadUpdates(home)
					s.note("installed", "自動剪歌姬 %s 安裝完成，可以開始使用。", cur.App)
					s.save(home)
				}
			}
			ui.finishProgress("安裝完成")
		} else {
			if a.Level == levelBlock {
				return 1, errors.New("這台電腦目前無法執行自動剪歌姬。\n\n" + summary(hw, a))
			}
			if releases != nil && trial == nil {
				if trial, err = nextUpdate(home, exe, cur); err != nil {
					reports.failure("UpdateError", "apply update", err, cur)
					return 1, err
				}
				if trial != nil && trial.Handoff != "" {
					return pass(trial)
				}
				cur, _ = ready(home)
			}
			a = assessInstalled(hw, cur)
			report.Assessment = a
			if !report.Seen && a.Level == levelWarn && !ui.quiet && !ui.yes && ui.hasDialog() {
				ui.dialog(summary(hw, a)+"\n程式會依這台電腦的狀況自動調整運算量。", false)
			}
			report.Seen = true
			ui.say(strings.TrimSpace(summary(hw, report.Assessment)))
		}
		if err := writeJSON(reportFile, report); err != nil {
			return 1, err
		}

		args := []string{"--supervised", "--home", home, "--launcher", exe}
		if !*headless && canPickFolder() {
			args = append(args, "--folder-picker")
		}
		if *headless {
			args = append(args, "--headless")
		}
		if *port > 0 {
			args = append(args, "--port", strconv.Itoa(*port))
		}
		if *threads > 0 {
			args = append(args, "--cpu-threads", strconv.Itoa(*threads))
		}
		args = append(args, dev.args()...)
		if reports != nil {
			args = append(args, "--report-url", reports.url)
		}
		data := location(home, "userdata")
		sess := &session{send: make(chan string, 4)}
		seen := endpoint
		if releases != nil && supportsUpdates(home, cur) {
			args = append(args, "--updates")
			up := newUpdater(home, releases, cur)
			up.onFeed = func(f *Feed) {
				if next := feedEndpoint(f, releases, builtin, *reportTo); next != seen {
					seen = next
					sess.tell("report " + next)
				}
			}
			active, running := reports, cur
			up.onFail = func(where string, err error) { active.failure("UpdateError", where, err, running) }
			up.onLog = func(line string) { sess.logf("%s", line) }
			sess.updater = up
			if j := trial; j != nil {
				if j.Staged != nil && j.Staged.Fallback != "" {
					sess.logf("更新到 %s：%s（%s → %s）", j.To.App, j.Staged.fallbackAfter(), j.From.Runtime, j.To.Runtime)
				}
				args = append(args, "--trial")
				sess.trial = func(url string) error {
					if err := checkHealth(url, j.To.App); err != nil {
						return err
					}
					if err := commitUpdate(home, j); err != nil {
						return err
					}
					up.start(ctx)
					return nil
				}
			} else {
				up.start(ctx)
			}
		}
		code, err := supervise(ctx, ui, home, data, cur, args, *headless, sess)
		if sess.updater != nil {
			sess.updater.stop()
			endpoint = seen
			reports = reporterFor(endpoint)
		}
		j := trial
		trial = nil
		if j != nil && !sess.passed {
			if ctx.Err() != nil || (err == nil && code == 0) {
				// Stopped by the user before the check finished.
				return 0, undoUpdate(home, exe, j, "", true)
			}
			logPath := filepath.Join(data, "logs", "launcher.log")
			reports.crash(code, logPath, cur)
			os.Rename(logPath, filepath.Join(data, "logs", "update-failed.log"))
			ui.say(fmt.Sprintf("%s 無法啟動，回到 %s", j.To.App, j.From.App))
			if err := undoUpdate(home, exe, j, "無法啟動", false); err != nil {
				return 1, err
			}
			if j.Swapped {
				return pass(&updateJournal{Kind: "restored", Handoff: nonce()})
			}
			continue
		}
		if err != nil {
			reports.crash(code, filepath.Join(data, "logs", "launcher.log"), cur)
			return 1, err
		}
		if code != restartCode {
			return code, nil
		}
	}
}

func absolute(p string) string {
	if abs, err := filepath.Abs(p); err == nil && !strings.HasPrefix(p, "~/") {
		return abs
	}
	return p
}

// applyRequest carries out a move asked for on the settings page.
func applyRequest(ctx context.Context, home string, ui *UI) {
	var req storageRequest
	if readJSON(requestFile(home), &req) != nil || req.Target == "" {
		return
	}
	os.Remove(requestFile(home))
	target, err := chooseStorage(home, req.Target)
	if err == nil {
		ui.showProgress()
		ui.progress("正在搬移檔案到 " + target)
		if err = setStorage(ctx, home, target, ui); err == nil {
			ui.finishProgress("檔案搬移完成")
		} else {
			ui.hideProgress()
		}
	}
	if err != nil {
		ui.say(err.Error())
		writeJSON(requestFile(home), storageRequest{Error: err.Error()})
	}
}

// planInstall settles where components go. The user is asked once; later attempts continue on their own.
// An empty root means the user cancelled.
func planInstall(home, root string, hw Hardware, list []Component, kind string, ui *UI) (string, Hardware, Assessment, error) {
	asking := !exists(locationsFile(home)) && !ui.yes && !ui.quiet && (ui.hasDialog() || ui.terminal())
	for {
		models := filepath.Join(root, "models")
		if samePath(root, storageRoot(home)) {
			models = location(home, "models")
		}
		todo := pending(root, models, list)
		need := spaceNeeded(todo)
		var size int64
		for _, c := range todo {
			size += c.Size
		}
		a := assess(hw, need)
		a.Runtime = kind
		text := summary(hw, a)
		if !asking {
			if a.Level == levelBlock {
				return "", hw, a, errors.New("無法安裝自動剪歌姬。\n\n" + text)
			}
			return root, hw, a, nil
		}
		text += fmt.Sprintf("\n將自動下載 %s，下載量約 %s，需要 %s 空間。\n檔案存放位置：%s\n（之後也可以在設定頁變更）", runtimeLabel(kind), gb(uint64(size)), gb(need), root)
		if ui.reports {
			text += "\n\n" + reportNotice
		}

		picked := ""
		if ui.hasDialog() {
			if a.Level == levelBlock {
				if !ui.askDialog(text + "\n\n要改用其他位置嗎？") {
					return "", hw, a, nil
				}
			} else {
				switch ui.chooseDialog(text, "開始", "變更位置") {
				case 1:
					return root, hw, a, nil
				case 0:
					return "", hw, a, nil
				}
			}
			if picked = pickFolder(); picked == "" {
				continue
			}
		} else {
			prompt := "按 Enter 開始，輸入其他資料夾路徑可變更位置，輸入 n 取消："
			if a.Level == levelBlock {
				prompt = "輸入其他資料夾路徑，或輸入 n 取消："
			}
			line, ok := ui.ask(text + "\n" + prompt)
			switch strings.ToLower(line) {
			case "n", "no":
				return "", hw, a, nil
			case "", "y", "yes":
				if !ok {
					return "", hw, a, nil
				}
				if a.Level == levelBlock {
					continue
				}
				return root, hw, a, nil
			}
			picked = absolute(strings.Trim(line, `"'`))
		}
		target, err := chooseStorage(home, picked)
		if err != nil {
			ui.notify(err.Error(), true)
			continue
		}
		root, hw = target, inspect(home, target)
	}
}
