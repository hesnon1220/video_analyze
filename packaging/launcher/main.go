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

const version = "1.0.0"

// Set at build time with -ldflags "-X main.defaultSource=... -X main.publicKeys=...".
var (
	defaultSource string
	publicKeys    string
)

type UI struct {
	console, allocated, quiet, yes bool
}

func (u *UI) say(text string) {
	if u.console {
		fmt.Fprintln(os.Stderr, text)
	}
}

func (u *UI) notify(text string, failure bool) {
	u.say(text)
	if !u.quiet && u.hasDialog() {
		u.dialog(text, failure)
	}
}

func (u *UI) confirm(text string) bool {
	if u.yes {
		u.say(text)
		return true
	}
	if !u.quiet && u.hasDialog() {
		return u.askDialog(text)
	}
	if info, err := os.Stdin.Stat(); err != nil || info.Mode()&os.ModeCharDevice == 0 {
		u.say(text + "\n加上 --yes 參數即可開始。")
		return false
	}
	fmt.Fprint(os.Stderr, text+" [Y/n] ")
	line, err := bufio.NewReader(os.Stdin).ReadString('\n')
	answer := strings.ToLower(strings.TrimSpace(line))
	return err == nil && (answer == "" || answer == "y" || answer == "yes")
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

func location(home, kind string) string {
	places := map[string]string{}
	readJSON(filepath.Join(home, "state", "locations.json"), &places)
	p := places[kind]
	switch {
	case p == "":
		return filepath.Join(home, kind)
	case filepath.IsAbs(p):
		return p
	}
	return filepath.Join(home, p)
}

func ready(home string) (Current, bool) {
	var c Current
	if readJSON(filepath.Join(home, "state", "current.json"), &c) != nil {
		return c, false
	}
	for kind, id := range map[string]string{"app": c.App, "runtime": c.Runtime, "tools": c.Tools} {
		if !safeID.MatchString(id) {
			return c, false
		}
		if _, err := os.Stat(filepath.Join(home, "components", kind, id)); err != nil {
			return c, false
		}
	}
	return c, true
}

func run(ui *UI) (int, error) {
	flags := flag.NewFlagSet("autoamv", flag.ContinueOnError)
	flags.SetOutput(os.Stderr)
	check := flags.Bool("check", false, "只檢測這台電腦並輸出 JSON")
	headless := flags.Bool("headless", false, "不開視窗，改為印出進入網址")
	yes := flags.Bool("yes", false, "自動確認所有詢問")
	source := flags.String("source", defaultSource, "元件下載來源")
	choice := flags.String("runtime", "", "指定下載 cpu 或 cuda 版")
	port := flags.Int("port", 0, "本機連接埠")
	threads := flags.Int("cpu-threads", 0, "分析執行緒數上限")
	minFree := flags.Float64("min-free-gb", -1, "開跑前要求的剩餘空間")
	selftest := flags.String("selftest", "", "")
	if err := flags.Parse(os.Args[1:]); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0, nil
		}
		return 2, err
	}
	ui.yes, ui.quiet = *yes, *headless || *check || *selftest != ""

	exe, err := os.Executable()
	if err != nil {
		return 1, err
	}
	if real, err := filepath.EvalSymlinks(exe); err == nil {
		exe = real
	}
	home := filepath.Dir(exe)
	state := filepath.Join(home, "state")
	data, models := location(home, "userdata"), location(home, "models")

	hw := detect(home, data)
	a := assess(hw, 0)
	report := Report{CheckedAt: time.Now().UTC().Format(time.RFC3339), Launcher: version, Hardware: hw, Assessment: a}
	if *check {
		b, _ := json.MarshalIndent(report, "", "  ")
		if ui.console {
			fmt.Println(string(b))
		} else {
			ui.dialog(summary(hw, a)+"建議："+runtimeLabel(a.Runtime), false)
		}
		return 0, nil
	}
	if a.Level == levelBlock {
		return 1, errors.New("這台電腦目前無法執行自動剪歌姬。\n\n" + summary(hw, a))
	}

	if err := os.MkdirAll(state, 0o755); err != nil {
		return 1, err
	}
	focus := filepath.Join(state, "focus.request")
	lock, err := lockFile(filepath.Join(state, "launcher.lock"))
	if err != nil {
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
			return 1, err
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
			return 1, err
		}
		todo := pending(home, models, list)
		need := spaceNeeded(todo)
		report.Assessment = assess(hw, need)
		report.Assessment.Runtime = got
		text := summary(hw, report.Assessment)
		if report.Assessment.Level == levelBlock {
			return 1, errors.New("無法安裝自動剪歌姬。\n\n" + text)
		}
		if !ui.confirm(fmt.Sprintf("%s\n將下載並安裝 %s，約需 %s 空間。要開始嗎？", text, runtimeLabel(got), gb(need))) {
			return 1, nil
		}
		ui.showProgress()
		err = install(ctx, src, home, models, list, ui)
		ui.hideProgress()
		if err != nil {
			return 1, err
		}
		report.Seen = true
		if cur, ok = ready(home); !ok {
			return 1, errors.New("安裝後找不到程式元件")
		}
	} else if !report.Seen {
		if a.Level == levelWarn && !ui.quiet && !ui.yes && ui.hasDialog() {
			ui.dialog(summary(hw, a)+"\n程式會依這台電腦的狀況自動調整運算量。", false)
		}
		report.Seen = true
	}
	if report.Hardware.Network == "" {
		ui.say(strings.TrimSpace(summary(hw, report.Assessment)))
	}
	if err := writeJSON(reportFile, report); err != nil {
		return 1, err
	}

	args := []string{"--supervised"}
	if *headless {
		args = append(args, "--headless")
	}
	if *port > 0 {
		args = append(args, "--port", strconv.Itoa(*port))
	}
	if *threads > 0 {
		args = append(args, "--cpu-threads", strconv.Itoa(*threads))
	}
	if *minFree >= 0 {
		args = append(args, "--min-free-gb", strconv.FormatFloat(*minFree, 'f', -1, 64))
	}
	if *selftest != "" {
		abs, _ := filepath.Abs(*selftest)
		args = append(args, "--selftest", abs)
	}
	return supervise(ctx, ui, home, data, cur, args, *headless)
}
