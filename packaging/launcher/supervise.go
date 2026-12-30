package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

func supervise(ctx context.Context, ui *UI, home, data string, cur Current, args []string, headless bool) (int, error) {
	// The parent-death signal on Linux belongs to the thread that started the child.
	runtime.LockOSThread()

	defer runtime.UnlockOSThread()
	root := storageRoot(home)
	python := pythonPath(filepath.Join(root, "components", "runtime", cur.Runtime))
	boot := filepath.Join(root, "components", "app", cur.App, "boot.py")
	cmd := exec.Command(python, append([]string{"-I", "-B", "-X", "utf8", boot}, args...)...)
	cmd.Dir = home
	prepareChild(cmd)

	logs := filepath.Join(data, "logs")
	if err := os.MkdirAll(logs, 0o755); err != nil {
		return 1, err
	}
	logPath := filepath.Join(logs, "launcher.log")
	os.Rename(logPath, filepath.Join(logs, "launcher.previous.log"))
	logFile, err := os.Create(logPath)
	if err != nil {
		return 1, err
	}
	defer logFile.Close()
	cmd.Stderr = logFile
	if ui.console && !ui.allocated {
		cmd.Stderr = io.MultiWriter(logFile, os.Stderr)
	}
	cmd.WaitDelay = 3 * time.Second

	control, err := cmd.StdinPipe()
	if err != nil {
		return 1, err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return 1, err
	}
	if err := cmd.Start(); err != nil {
		return 1, fmt.Errorf("無法啟動後端：%w", err)
	}
	g := adopt(cmd)
	defer g.kill()

	done := make(chan error, 1)
	go func() {
		lines := bufio.NewScanner(out)
		for lines.Scan() {
			if headless {
				fmt.Println(lines.Text())
			}
		}
		io.Copy(io.Discard, out)
		done <- cmd.Wait()
	}()

	focus := filepath.Join(home, "state", "focus.request")
	tick := time.NewTicker(400 * time.Millisecond)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			control.Close()
			select {
			case <-done:
			case <-time.After(10 * time.Second):
				cmd.Process.Kill()
			}
			return 0, nil
		case <-tick.C:
			if os.Remove(focus) == nil {
				io.WriteString(control, "focus\n")
			}
		case err := <-done:
			var exit *exec.ExitError
			if errors.As(err, &exit) {
				g.kill()
				if exit.ExitCode() == restartCode {
					return restartCode, nil
				}
				return exit.ExitCode(), fmt.Errorf("自動剪歌姬異常結束。\n%s\n\n詳細記錄：%s", tail(logPath), logPath)
			}
			return 0, nil
		}
	}
}

func tail(p string) string {
	b, _ := os.ReadFile(p)
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) > 6 {
		lines = lines[len(lines)-6:]
	}
	return strings.Join(lines, "\n")
}
