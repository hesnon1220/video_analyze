package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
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

// LauncherFile is a newer launcher shipped with a release.
type LauncherFile struct {
	Version string `json:"version"`
	File    string `json:"file"`
	SHA256  string `json:"sha256"`
	Size    int64  `json:"size"`
}

// handoffEnv carries the journal nonce from an old launcher to the one replacing it.
const handoffEnv = "AUTOAMV_HANDOFF"

func (l LauncherFile) valid() bool {
	return safeRel(l.File) && hexSum.MatchString(l.SHA256) && l.Size > 0 && l.Size < 256<<20
}

// newerLauncher returns the launcher this manifest offers when it is newer than the running one.
func (m *Manifest) newerLauncher() *LauncherFile {
	l, ok := m.Launchers[platformName()]
	if !ok || !l.valid() || versionAtLeast(version, l.Version) {
		return nil
	}
	if _, ok := parseVersion(l.Version); !ok {
		return nil
	}
	if m.MinLauncher != "" && !versionAtLeast(l.Version, m.MinLauncher) {
		return nil
	}
	return &l
}

func exeSuffix() string {
	if runtime.GOOS == "windows" {
		return ".exe"
	}
	return ""
}

func launcherDir(home string) string { return filepath.Join(home, "state", "launcher") }
func stagedLauncher(home string) string {
	return filepath.Join(launcherDir(home), "next"+exeSuffix())
}
func oldLauncher(home string) string {
	return filepath.Join(launcherDir(home), "previous"+exeSuffix())
}

func fileSum(p string) string {
	f, err := os.Open(p)
	if err != nil {
		return ""
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return ""
	}
	return hex.EncodeToString(h.Sum(nil))
}

// probeLauncher makes sure a downloaded launcher runs on this machine.
var probeLauncher = func(p, want string) error {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, p, "--version")
	hideWindow(cmd)
	out, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("新的啟動程式無法執行：%w", err)
	}
	if strings.TrimSpace(string(out)) != want {
		return errors.New("新的啟動程式版本不符")
	}
	return nil
}

func (s *Source) fetchLauncher(ctx context.Context, home string, l LauncherFile) error {
	dest := stagedLauncher(home)
	if fileSum(dest) == l.SHA256 {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
		return err
	}
	tmp := dest + ".download"
	os.Remove(tmp)
	os.Remove(tmp + ".part")
	if err := s.fetchVerified(ctx, Download{URL: l.File, SHA256: l.SHA256, Size: l.Size}, tmp, func(int64) {}); err != nil {
		return err
	}
	if err := os.Chmod(tmp, 0o755); err != nil {
		return err
	}
	os.Remove(dest)
	if err := replaceFile(tmp, dest); err != nil {
		return err
	}
	if err := probeLauncher(dest, l.Version); err != nil {
		os.Remove(dest)
		return err
	}
	return nil
}

// putLauncher replaces the executable at exe, which may be running.
func putLauncher(from, exe string) error {
	tmp := exe + ".new"
	if err := copyFile(from, tmp, 0o755); err != nil {
		return err
	}
	if runtime.GOOS != "windows" {
		os.Chmod(tmp, 0o755)
		return os.Rename(tmp, exe)
	}
	// Windows lets a running executable be renamed but not overwritten.
	aside := filepath.Join(launcherDir(filepath.Dir(exe)), fmt.Sprintf("aside-%d.exe", time.Now().UnixNano()))
	if err := replaceFile(exe, aside); err != nil {
		os.Remove(tmp)
		return err
	}
	if err := replaceFile(tmp, exe); err != nil {
		replaceFile(aside, exe)
		os.Remove(tmp)
		return err
	}
	return nil
}

func swapLauncher(home, exe string, l LauncherFile) error {
	next := stagedLauncher(home)
	if fileSum(next) != l.SHA256 {
		return errors.New("下載的啟動程式已損毀")
	}
	if err := copyFile(exe, oldLauncher(home), 0o755); err != nil {
		return err
	}
	return putLauncher(next, exe)
}

func restoreLauncher(home, exe string) error {
	old := oldLauncher(home)
	if !exists(old) {
		return errors.New("找不到原本的啟動程式")
	}
	if fileSum(old) == fileSum(exe) {
		return nil
	}
	return putLauncher(old, exe)
}

func tidyLauncher(home string, keepNext bool) {
	entries, _ := os.ReadDir(launcherDir(home))
	for _, e := range entries {
		p := filepath.Join(launcherDir(home), e.Name())
		if keepNext && p == stagedLauncher(home) {
			continue
		}
		os.Remove(p)
	}
	os.Remove(launcherDir(home))
}
