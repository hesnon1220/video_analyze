package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"regexp"
	"strings"
)

func attachOutput() bool { return true }
func allowFocus()        {}

var (
	progressCmd *exec.Cmd
	progressIn  io.WriteCloser
	percent     = regexp.MustCompile(`(\d+)%`)
)

func (u *UI) showProgress() {
	if u.quiet || progressCmd != nil {
		return
	}
	cmd, ok := zenity("--progress", "--auto-close", "--no-cancel", "--width=420", "--text=準備中")
	if !ok {
		return
	}
	in, err := cmd.StdinPipe()
	if err != nil || cmd.Start() != nil {
		return
	}
	progressCmd, progressIn = cmd, in
}

func (u *UI) hideProgress() {
	if progressCmd == nil {
		return
	}
	progressIn.Close()
	progressCmd.Process.Kill()
	progressCmd.Wait()
	progressCmd, progressIn = nil, nil
}

func (u *UI) ownsProgress() bool { return progressCmd != nil }

func (u *UI) progress(text string) {
	u.say(text)
	if progressIn == nil {
		return
	}
	fmt.Fprintf(progressIn, "# %s\n", text)
	if m := percent.FindStringSubmatch(text); m != nil {
		value := m[1]
		if value == "100" {
			value = "99" // 100 would close the dialog between components
		}
		fmt.Fprintln(progressIn, value)
	}
}

func graphical() bool {
	return os.Getenv("DISPLAY") != "" || os.Getenv("WAYLAND_DISPLAY") != ""
}

// zenity shows messages when the launcher was started from a file manager.
func zenity(args ...string) (*exec.Cmd, bool) {
	if info, err := os.Stderr.Stat(); err == nil && info.Mode()&os.ModeCharDevice != 0 {
		return nil, false
	}
	if !graphical() {
		return nil, false
	}
	if _, err := os.Stat("/usr/bin/zenity"); err != nil {
		return nil, false
	}
	return exec.Command("/usr/bin/zenity", append([]string{"--no-markup", "--title=自動剪歌姬"}, args...)...), true
}

func (u *UI) dialog(text string, failure bool) {
	kind := "--info"
	if failure {
		kind = "--error"
	}
	if cmd, ok := zenity(kind, "--text="+text); ok && !u.quiet {
		cmd.Run()
	}
}

func (u *UI) askDialog(text string) bool {
	cmd, ok := zenity("--question", "--text="+text)
	return ok && cmd.Run() == nil
}

// chooseDialog offers two actions and cancel. It returns 1, 2 or 0.
func (u *UI) chooseDialog(text, first, second string) int {
	cmd, ok := zenity("--question", "--text="+text, "--ok-label="+first, "--cancel-label=取消", "--extra-button="+second)
	if !ok {
		return 0
	}
	out, err := cmd.Output()
	if err == nil {
		return 1
	}
	var exit *exec.ExitError
	if errors.As(err, &exit) && strings.TrimSpace(string(out)) == second {
		return 2
	}
	return 0
}

func (u *UI) hasDialog() bool {
	_, ok := zenity()
	return ok
}

func picker() *exec.Cmd {
	if !graphical() {
		return nil
	}
	home, _ := os.UserHomeDir()
	if _, err := os.Stat("/usr/bin/zenity"); err == nil {
		return exec.Command("/usr/bin/zenity", "--file-selection", "--directory", "--title=選擇自動剪歌姬的檔案存放位置", "--filename="+home+"/")
	}
	if _, err := os.Stat("/usr/bin/kdialog"); err == nil {
		return exec.Command("/usr/bin/kdialog", "--getexistingdirectory", home, "--title", "選擇自動剪歌姬的檔案存放位置")
	}
	return nil
}

func canPickFolder() bool { return picker() != nil }

func pickFolder() string {
	cmd := picker()
	if cmd == nil {
		return ""
	}
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	return strings.TrimRight(string(out), "\r\n")
}
