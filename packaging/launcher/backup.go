package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// Backups hold settings and the JSON descriptions of projects and jobs. Media stays where it is.

func backupDir(home, name string) string {
	return filepath.Join(location(home, "userdata"), "backups", name)
}

func outputDir(home string) string { return filepath.Join(location(home, "userdata"), "output") }

func descriptors(output string) ([]string, error) {
	var found []string
	err := filepath.WalkDir(output, func(p string, e fs.DirEntry, err error) error {
		if err != nil {
			if p == output && errors.Is(err, fs.ErrNotExist) {
				return nil
			}
			return err
		}
		rel, _ := filepath.Rel(output, p)
		parts := strings.Split(filepath.ToSlash(rel), "/")
		if e.IsDir() {
			// Uploaded material is the user's own and never rewritten.
			if len(parts) == 3 && parts[2] == "input" {
				return filepath.SkipDir
			}
			return nil
		}
		if e.Type().IsRegular() && strings.HasSuffix(e.Name(), ".json") {
			found = append(found, rel)
		}
		return nil
	})
	return found, err
}

func copyFile(from, to string, perm os.FileMode) error {
	info, err := os.Stat(from)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(to), 0o755); err != nil {
		return err
	}
	in, err := os.Open(from)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp := to + ".amvtmp"
	out, err := os.OpenFile(tmp, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, perm)
	if err != nil {
		return err
	}
	n, err := io.Copy(out, in)
	if err == nil {
		err = out.Sync()
	}
	if cerr := out.Close(); err == nil {
		err = cerr
	}
	if err == nil && n != info.Size() {
		err = fmt.Errorf("複製不完整：%s", from)
	}
	if err == nil {
		os.Chtimes(tmp, info.ModTime(), info.ModTime())
		err = replaceFile(tmp, to)
	}
	if err != nil {
		os.Remove(tmp)
	}
	return err
}

func makeBackup(home, name string) error {
	output, dir := outputDir(home), backupDir(home, name)
	files, err := descriptors(output)
	if err != nil {
		return err
	}
	var size uint64
	for _, rel := range files {
		if info, err := os.Stat(filepath.Join(output, rel)); err == nil {
			size += uint64(info.Size())
		}
	}
	if err := os.MkdirAll(filepath.Dir(dir), 0o755); err != nil {
		return err
	}
	if d := diskAt(filepath.Dir(dir)); d.Total > 0 && d.Free < size+64<<20 {
		return fmt.Errorf("備份設定需要 %s，磁碟只剩 %s", gb(size+64<<20), gb(d.Free))
	}
	tmp := dir + ".tmp"
	os.RemoveAll(tmp)
	if err := os.MkdirAll(tmp, 0o700); err != nil {
		return err
	}
	for _, rel := range files {
		if err := copyFile(filepath.Join(output, rel), filepath.Join(tmp, rel), 0o600); err != nil {
			os.RemoveAll(tmp)
			return err
		}
	}
	os.RemoveAll(dir)
	return replaceFile(tmp, dir)
}

func sameContent(a, b string) bool {
	x, err1 := os.Stat(a)
	y, err2 := os.Stat(b)
	if err1 != nil || err2 != nil || x.Size() != y.Size() {
		return false
	}
	p, err1 := os.ReadFile(a)
	q, err2 := os.ReadFile(b)
	return err1 == nil && err2 == nil && bytes.Equal(p, q)
}

// restoreBackup puts the saved descriptions back and removes those created since. It can be repeated.
func restoreBackup(home, name string) error {
	output, dir := outputDir(home), backupDir(home, name)
	if !safeID.MatchString(name) || !exists(dir) {
		return errors.New("找不到更新前的備份")
	}
	saved, err := descriptors(dir)
	if err != nil {
		return err
	}
	now, err := descriptors(output)
	if err != nil {
		return err
	}
	keep := map[string]bool{}
	for _, rel := range saved {
		keep[rel] = true
		from, to := filepath.Join(dir, rel), filepath.Join(output, rel)
		if sameContent(from, to) {
			continue
		}
		if err := copyFile(from, to, 0o644); err != nil {
			return err
		}
	}
	for _, rel := range now {
		if !keep[rel] {
			if err := os.Remove(filepath.Join(output, rel)); err != nil {
				return err
			}
		}
	}
	return nil
}

// unfinishedJobs reports work the backend would resume on its next start.
func unfinishedJobs(home string) bool {
	files, _ := filepath.Glob(filepath.Join(globEscape(outputDir(home)), "jobs", "*", "job.json"))
	for _, f := range files {
		var job struct {
			Status string `json:"status"`
		}
		if readJSON(f, &job) == nil && (job.Status == "queued" || job.Status == "running") {
			return true
		}
	}
	return false
}

func globEscape(p string) string {
	if filepath.Separator == '\\' {
		return strings.NewReplacer("[", "[[]", "*", "[*]", "?", "[?]").Replace(p)
	}
	return strings.NewReplacer(`\`, `\\`, "[", `\[`, "*", `\*`, "?", `\?`).Replace(p)
}
