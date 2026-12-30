package main

import (
	"os"
	"os/exec"
)

func attachOutput() bool { return true }

func (u *UI) showProgress() {}
func (u *UI) hideProgress() {}
func allowFocus()           {}

// zenity shows messages when the launcher was started from a file manager.
func zenity(args ...string) (*exec.Cmd, bool) {
	if info, err := os.Stderr.Stat(); err == nil && info.Mode()&os.ModeCharDevice != 0 {
		return nil, false
	}
	if os.Getenv("DISPLAY") == "" && os.Getenv("WAYLAND_DISPLAY") == "" {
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

func (u *UI) hasDialog() bool {
	_, ok := zenity()
	return ok
}
