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
	"sync"
	"time"
)

// controlPrefix marks lines meant for the launcher.
const controlPrefix = "@autoamv "

var trialTimeout = 5 * time.Minute

// openTimeout bounds how long a finished progress window waits for the application window.
var openTimeout = 20 * time.Second

// session connects a running backend to the updater.
type session struct {
	updater *Updater
	// trial is set on the first start after switching versions.
	trial func(url string) error
	// send carries lines to the backend.
	send chan string
	// passed reports whether the trial succeeded.
	passed bool

	mu      sync.Mutex
	log     io.Writer
	pending []string
}

// logf adds a line to launcher.log, holding it until the log is open.
func (s *session) logf(format string, args ...any) {
	line := fmt.Sprintf(format, args...) + "\n"
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.log == nil {
		s.pending = append(s.pending, line)
		return
	}
	io.WriteString(s.log, line)
}

func (s *session) attachLog(w io.Writer) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.log = w
	if w != nil {
		for _, line := range s.pending {
			io.WriteString(w, line)
		}
		s.pending = nil
	}
}

func (s *session) tell(line string) {
	select {
	case s.send <- line:
	default:
	}
}

func supervise(ctx context.Context, ui *UI, home, data string, cur Current, args []string, headless bool, sess *session) (int, error) {
	// The parent-death signal on Linux belongs to the thread that started the child.
	runtime.LockOSThread()

	defer runtime.UnlockOSThread()
	defer ui.hideProgress()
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
	sess.attachLog(cmd.Stderr)
	defer sess.attachLog(nil)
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
	readyAt := make(chan string, 1)
	opened := make(chan struct{}, 1)
	go func() {
		lines := bufio.NewScanner(out)
		for lines.Scan() {
			if msg, ok := strings.CutPrefix(lines.Text(), controlPrefix); ok {
				if msg == "opened" {
					select {
					case opened <- struct{}{}:
					default:
					}
				}
				if url, ok := strings.CutPrefix(msg, "ready "); ok {
					select {
					case readyAt <- url:
					default:
					}
				}
				continue
			}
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
	var deadline <-chan time.Time
	if sess.trial != nil {
		deadline = time.After(trialTimeout)
	}
	abort := func(err error) (int, error) {
		control.Close()
		select {
		case <-done:
		case <-time.After(10 * time.Second):
			cmd.Process.Kill()
			g.kill()
			<-done
		}
		return 1, err
	}
	var openBy <-chan time.Time
	if ui.ownsProgress() {
		openBy = time.After(openTimeout)
	}
	for {
		select {
		case <-opened:
			ui.hideProgress()
		case <-openBy:
			ui.hideProgress()
		case url := <-readyAt:
			if sess.trial == nil || sess.passed {
				continue
			}
			if err := sess.trial(url); err != nil {
				fmt.Fprintln(logFile, err)
				return abort(err)
			}
			sess.passed, deadline = true, nil
			io.WriteString(control, "commit\n")
		case <-deadline:
			return abort(errors.New("新版本啟動逾時"))
		case line := <-sess.send:
			io.WriteString(control, line+"\n")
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
			if sess.updater != nil {
				sess.updater.poll()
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
