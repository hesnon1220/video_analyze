package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

const (
	storageMarker = ".autoamv"
	storageName   = "AutoAMV"
)

// Everything that lives in the chosen storage folder. Only state/ stays beside the launcher.
var stored = []string{"components", "models", "userdata", "updates"}

type moveJournal struct {
	From string `json:"from"`
	To   string `json:"to"`
}

type storageRequest struct {
	Target string `json:"target,omitempty"`
	Error  string `json:"error,omitempty"`
}

func locationsFile(home string) string { return filepath.Join(home, "state", "locations.json") }
func journalFile(home string) string   { return filepath.Join(home, "state", "move.json") }
func requestFile(home string) string   { return filepath.Join(home, "state", "storage-request.json") }

func places(home string) map[string]string {
	p := map[string]string{}
	readJSON(locationsFile(home), &p)
	return p
}

func resolve(home, p string) string {
	if filepath.IsAbs(p) {
		return filepath.Clean(p)
	}
	return filepath.Join(home, p)
}

func storageRoot(home string) string {
	if p := places(home)["storage"]; p != "" {
		return resolve(home, p)
	}
	return home
}

func location(home, kind string) string {
	if p := places(home)[kind]; p != "" {
		return resolve(home, p)
	}
	return filepath.Join(storageRoot(home), kind)
}

func saveStorage(home, root string) error {
	p := map[string]string{}
	if !samePath(home, root) {
		p["storage"] = root
	}
	return writeJSON(locationsFile(home), p)
}

func samePath(a, b string) bool {
	a, b = filepath.Clean(a), filepath.Clean(b)
	if runtime.GOOS == "windows" {
		return strings.EqualFold(a, b)
	}
	return a == b
}

func within(root, target string) bool {
	if runtime.GOOS == "windows" {
		root, target = strings.ToLower(root), strings.ToLower(target)
	}
	return inside(root, target)
}

func exists(p string) bool {
	_, err := os.Lstat(p)
	return err == nil
}

func emptyDir(dir string) bool {
	entries, err := os.ReadDir(dir)
	if errors.Is(err, fs.ErrNotExist) {
		return true
	}
	if err != nil {
		return false
	}
	for _, e := range entries {
		if e.Name() != storageMarker {
			return false
		}
	}
	return true
}

func hasStored(root string) bool {
	for _, name := range stored {
		if exists(filepath.Join(root, name)) {
			return true
		}
	}
	return false
}

// realPath resolves links in the existing part of p.
func realPath(p string) string {
	base := existing(p)
	real, err := filepath.EvalSymlinks(base)
	if err != nil {
		return p
	}
	rel, _ := filepath.Rel(base, p)
	return filepath.Join(real, rel)
}

// chooseStorage turns the folder a user picked into a dedicated storage folder.
func chooseStorage(home, picked string) (string, error) {
	picked = strings.Trim(strings.TrimSpace(picked), `"`)
	if rest, ok := strings.CutPrefix(picked, "~/"); ok {
		if h, err := os.UserHomeDir(); err == nil {
			picked = filepath.Join(h, rest)
		}
	}
	if picked == "" || !filepath.IsAbs(picked) {
		return "", errors.New("請輸入完整的資料夾路徑")
	}
	target := realPath(filepath.Clean(picked))
	if info, err := os.Stat(target); err == nil && !info.IsDir() {
		return "", errors.New("這個位置是檔案，請選擇資料夾")
	}
	current := storageRoot(home)
	if samePath(target, home) || samePath(target, current) {
		return target, nil
	}
	// Keep our files together and apart from whatever the user already has there.
	if filepath.Dir(target) == target || (!emptyDir(target) && !exists(filepath.Join(target, storageMarker))) {
		target = filepath.Join(target, storageName)
		if samePath(target, home) || samePath(target, current) {
			return target, nil
		}
	}
	for _, root := range []string{home, current} {
		for _, name := range append([]string{"state"}, stored...) {
			if within(filepath.Join(root, name), target) {
				return "", errors.New("不能選在目前存放資料的資料夾裡面")
			}
		}
	}
	if within(target, home) {
		return "", errors.New("不能選擇包含啟動程式的上層資料夾")
	}
	if !emptyDir(target) {
		if !exists(filepath.Join(target, storageMarker)) {
			return "", fmt.Errorf("%s 已經有其他檔案，請選擇別的位置", target)
		}
		if hasStored(current) {
			return "", fmt.Errorf("%s 已經有另一份自動剪歌姬的資料，請選擇空的資料夾", target)
		}
	}
	disk := diskAt(existing(target))
	if !disk.Writable {
		return "", errors.New("無法寫入這個位置，請選擇有寫入權限的資料夾")
	}
	if disk.NoExec {
		return "", errors.New("這個磁碟禁止執行程式（noexec），請選擇其他磁碟")
	}
	return target, nil
}

func claim(home, root string) error {
	if samePath(home, root) {
		return nil
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		return fmt.Errorf("無法建立資料夾：%w", err)
	}
	return os.WriteFile(filepath.Join(root, storageMarker), []byte("AutoAMV storage\n"), 0o644)
}

func release(home, root string) {
	if samePath(home, root) || !emptyDir(root) {
		return
	}
	os.Remove(filepath.Join(root, storageMarker))
	os.Remove(root)
}

func treeSize(root string) uint64 {
	var total uint64
	filepath.WalkDir(root, func(_ string, e fs.DirEntry, err error) error {
		if err == nil && e.Type().IsRegular() {
			if info, err := e.Info(); err == nil {
				total += uint64(info.Size())
			}
		}
		return nil
	})
	return total
}

func copyTree(ctx context.Context, from, to string, copied func(int64)) error {
	return filepath.WalkDir(from, func(p string, e fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		rel, _ := filepath.Rel(from, p)
		dest := filepath.Join(to, rel)
		info, err := e.Info()
		if err != nil {
			return err
		}
		switch {
		case e.IsDir():
			return os.MkdirAll(dest, 0o755)
		case info.Mode()&fs.ModeSymlink != 0:
			link, err := os.Readlink(p)
			if err != nil {
				return err
			}
			return os.Symlink(link, dest)
		case !info.Mode().IsRegular():
			return nil
		}
		in, err := os.Open(p)
		if err != nil {
			return err
		}
		defer in.Close()
		out, err := os.OpenFile(dest, os.O_CREATE|os.O_EXCL|os.O_WRONLY, info.Mode().Perm()|0o200)
		if err != nil {
			return err
		}
		n, err := io.Copy(out, in)
		if cerr := out.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return err
		}
		if n != info.Size() {
			return fmt.Errorf("複製不完整：%s", p)
		}
		os.Chtimes(dest, info.ModTime(), info.ModTime())
		copied(n)
		return nil
	})
}

var renameDir = func(from, to string) error {
	if !strings.EqualFold(filepath.VolumeName(from), filepath.VolumeName(to)) {
		return errors.New("different volume")
	}
	return replaceFile(from, to)
}

// setStorage switches to target and carries existing files along.
func setStorage(ctx context.Context, home, target string, ui *UI) error {
	from := storageRoot(home)
	if p := places(home); p["userdata"] != "" || p["models"] != "" {
		return errors.New("目前使用個別指定的資料位置，無法自動搬移")
	}
	if samePath(from, target) {
		return saveStorage(home, target)
	}
	if !hasStored(from) {
		if err := claim(home, target); err != nil {
			return err
		}
		if err := saveStorage(home, target); err != nil {
			return err
		}
		release(home, from)
		return nil
	}
	for _, name := range stored {
		if exists(filepath.Join(target, name)) {
			return fmt.Errorf("%s 已經存在，無法搬移", filepath.Join(target, name))
		}
	}
	if err := claim(home, target); err != nil {
		return err
	}
	if err := writeJSON(journalFile(home), moveJournal{from, target}); err != nil {
		return err
	}
	err := carry(ctx, from, target, ui)
	if err == nil {
		err = saveStorage(home, target)
	}
	if rerr := recoverMove(home); rerr != nil {
		return rerr
	}
	if err != nil {
		return fmt.Errorf("搬移失敗，檔案仍在原來的位置：%w", err)
	}
	return nil
}

func carry(ctx context.Context, from, to string, ui *UI) error {
	var total, done uint64
	shown := -1
	checked := false
	for _, name := range stored {
		src, dst := filepath.Join(from, name), filepath.Join(to, name)
		if !exists(src) {
			continue
		}
		if renameDir(src, dst) == nil {
			continue
		}
		if !checked {
			checked = true
			for _, rest := range stored {
				total += treeSize(filepath.Join(from, rest))
			}
			if free := diskAt(to).Free; free < total+gib/2 {
				return fmt.Errorf("需要 %s，新位置只剩 %s", gb(total+gib/2), gb(free))
			}
		}
		err := copyTree(ctx, src, dst, func(n int64) {
			done += uint64(n)
			if pct := int(done * 100 / max(total, 1)); pct != shown && pct%5 == 0 {
				shown = pct
				ui.progress(fmt.Sprintf("搬移檔案：%d%%", pct))
			}
		})
		if err != nil {
			return err
		}
	}
	return nil
}

// recoverMove finishes or undoes a move. locations.json decides which side is authoritative.
func recoverMove(home string) error {
	var j moveJournal
	if err := readJSON(journalFile(home), &j); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("無法讀取搬移紀錄：%w", err)
	}
	if !exists(j.From) || !exists(j.To) {
		return fmt.Errorf("上次搬移尚未完成，請確認 %s 與 %s 都能存取", j.From, j.To)
	}
	if samePath(storageRoot(home), j.To) {
		for _, name := range stored {
			if err := os.RemoveAll(filepath.Join(j.From, name)); err != nil {
				return fmt.Errorf("無法清除舊位置的檔案：%w", err)
			}
		}
		if err := os.Remove(journalFile(home)); err != nil {
			return err
		}
		release(home, j.From)
		return nil
	}
	for _, name := range stored {
		src, dst := filepath.Join(j.From, name), filepath.Join(j.To, name)
		if !exists(dst) {
			continue
		}
		var err error
		if exists(src) {
			err = os.RemoveAll(dst)
		} else {
			err = replaceFile(dst, src)
		}
		if err != nil {
			return fmt.Errorf("無法還原搬移：%w", err)
		}
	}
	if err := os.Remove(journalFile(home)); err != nil {
		return err
	}
	release(home, j.To)
	return nil
}
