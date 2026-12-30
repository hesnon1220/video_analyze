package main

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
)

// Download is one file fetched to assemble a component. URL is an HTTPS address
// at the original publisher or a path relative to the release source.
type Download struct {
	URL     string   `json:"url"`
	SHA256  string   `json:"sha256"`
	Size    int64    `json:"size"`
	Format  string   `json:"format"` // file, zip, wheel, targz, tarxz, vcredist
	Dest    string   `json:"dest,omitempty"`
	Strip   int      `json:"strip,omitempty"`
	Include []string `json:"include,omitempty"`
	Exclude []string `json:"exclude,omitempty"`
}

func safeRel(p string) bool {
	return safePart.MatchString(p) && path.Clean(p) == p && !strings.HasPrefix(p, "..")
}

func localPath(name string) (string, bool) {
	local := filepath.FromSlash(name)
	return local, name != "" && !strings.ContainsAny(name, "\\:") && filepath.IsLocal(local)
}

func (d Download) valid() bool {
	if !hexSum.MatchString(d.SHA256) || d.Size <= 0 || d.Strip < 0 {
		return false
	}
	switch d.Format {
	case "file", "zip", "wheel", "targz", "tarxz":
	case "vcredist":
		if !validVCRedist(d) {
			return false
		}
	default:
		return false
	}
	if d.Dest != "" || d.Format == "file" {
		if _, ok := localPath(d.Dest); !ok {
			return false
		}
	}
	if !strings.Contains(d.URL, "://") {
		return safeRel(d.URL)
	}
	u, err := url.Parse(d.URL)
	if err != nil || u.Host == "" || u.User != nil {
		return false
	}
	return u.Scheme == "https" || (u.Scheme == "http" && isLoopback(u))
}

func (d Download) label() string {
	name, _ := url.PathUnescape(path.Base(d.URL))
	return name
}

// place maps an archive entry to its location inside the component.
func (d Download) place(name string) (string, bool) {
	name = strings.TrimPrefix(strings.TrimSuffix(name, "/"), "./")
	parts := strings.Split(name, "/")
	if len(parts) <= d.Strip {
		return "", false
	}
	name = strings.Join(parts[d.Strip:], "/")
	if name == "" {
		return "", false
	}
	if len(d.Include) > 0 && !hasPrefix(name, d.Include) {
		return "", false
	}
	if hasPrefix(name, d.Exclude) {
		return "", false
	}
	if d.Format == "wheel" {
		var ok bool
		if name, ok = wheelPath(name); !ok {
			return "", false
		}
	}
	return path.Join(d.Dest, name), true
}

func hasPrefix(name string, prefixes []string) bool {
	for _, p := range prefixes {
		if strings.HasPrefix(name, p) {
			return true
		}
	}
	return false
}

func sitePackages() string {
	if runtime.GOOS == "windows" {
		return "Lib/site-packages"
	}
	return "lib/python3.11/site-packages"
}

// wheelPath lays out a wheel the way pip does, without console scripts.
func wheelPath(name string) (string, bool) {
	top, rest, _ := strings.Cut(name, "/")
	if !strings.HasSuffix(top, ".data") || rest == "" {
		return sitePackages() + "/" + name, true
	}
	kind, rest, _ := strings.Cut(rest, "/")
	switch kind {
	case "purelib", "platlib":
		return sitePackages() + "/" + rest, rest != ""
	case "data":
		return rest, rest != ""
	}
	return "", false
}

type assembler struct {
	ctx   context.Context
	root  string
	left  int64
	links [][2]string
}

func (a *assembler) target(name string) (string, error) {
	local, ok := localPath(name)
	if !ok {
		return "", fmt.Errorf("壓縮檔含有不允許的路徑：%s", name)
	}
	target := filepath.Join(a.root, local)
	// Never write through a link left by an earlier download.
	for dir := filepath.Dir(target); dir != a.root && inside(a.root, dir); dir = filepath.Dir(dir) {
		if info, err := os.Lstat(dir); err == nil {
			if !info.IsDir() {
				return "", fmt.Errorf("壓縮檔含有不允許的路徑：%s", name)
			}
			break
		}
	}
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return "", err
	}
	os.Remove(target)
	return target, nil
}

func (a *assembler) write(name string, in io.Reader, mode os.FileMode) error {
	if err := a.ctx.Err(); err != nil {
		return err
	}
	target, err := a.target(name)
	if err != nil {
		return err
	}
	perm := os.FileMode(0o644)
	if mode&0o111 != 0 {
		perm = 0o755
	}
	out, err := os.OpenFile(target, os.O_CREATE|os.O_EXCL|os.O_WRONLY, perm)
	if err != nil {
		return err
	}
	n, err := io.Copy(out, io.LimitReader(in, a.left+1))
	if cerr := out.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	if a.left -= n; a.left < 0 {
		return errors.New("解壓後的大小超過清單記載")
	}
	return nil
}

func (a *assembler) link(name, to string) error {
	dest := filepath.FromSlash(to)
	target := filepath.Join(a.root, filepath.FromSlash(name))
	if _, ok := localPath(name); !ok || runtime.GOOS == "windows" || filepath.IsAbs(dest) ||
		!inside(a.root, filepath.Join(filepath.Dir(target), dest)) {
		return fmt.Errorf("壓縮檔含有不允許的連結：%s", name)
	}
	a.links = append(a.links, [2]string{name, dest})
	return nil
}

func (a *assembler) finishLinks() error {
	links := a.links
	a.links = nil
	for _, l := range links {
		target, err := a.target(l[0])
		if err != nil {
			return err
		}
		if err := os.Symlink(l[1], target); err != nil {
			return err
		}
	}
	return nil
}

func (a *assembler) unzip(d Download, file string) error {
	z, err := zip.OpenReader(file)
	if err != nil {
		return err
	}
	defer z.Close()
	for _, f := range z.File {
		mode := f.Mode()
		if mode.IsDir() {
			continue
		}
		if _, ok := localPath(f.Name); !ok {
			return fmt.Errorf("壓縮檔含有不允許的路徑：%s", f.Name)
		}
		name, ok := d.place(f.Name)
		if !ok {
			continue
		}
		in, err := f.Open()
		if err != nil {
			return err
		}
		switch {
		case mode&os.ModeSymlink != 0:
			var to []byte
			if to, err = io.ReadAll(io.LimitReader(in, 4096)); err == nil {
				err = a.link(name, string(to))
			}
		case mode.IsRegular():
			err = a.write(name, in, mode)
		default:
			err = fmt.Errorf("壓縮檔含有不支援的檔案：%s", f.Name)
		}
		in.Close()
		if err != nil {
			return err
		}
	}
	return a.finishLinks()
}

func (a *assembler) untar(d Download, r io.Reader) error {
	t := tar.NewReader(r)
	for {
		h, err := t.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		if h.Typeflag == tar.TypeDir || h.Typeflag == tar.TypeXGlobalHeader {
			continue
		}
		if _, ok := localPath(h.Name); !ok {
			return fmt.Errorf("壓縮檔含有不允許的路徑：%s", h.Name)
		}
		name, ok := d.place(h.Name)
		if !ok {
			continue
		}
		switch h.Typeflag {
		case tar.TypeReg:
			err = a.write(name, t, h.FileInfo().Mode())
		case tar.TypeSymlink:
			err = a.link(name, h.Linkname)
		default:
			err = fmt.Errorf("壓縮檔含有不支援的檔案：%s", h.Name)
		}
		if err != nil {
			return err
		}
	}
	return a.finishLinks()
}

func helper(ctx context.Context, python string, args ...string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, python, append([]string{"-I", "-B", "-X", "utf8"}, args...)...)
	cmd.Env = []string{}
	if v := os.Getenv("SYSTEMROOT"); v != "" {
		cmd.Env = append(cmd.Env, "SYSTEMROOT="+v)
	}
	hideWindow(cmd)
	return cmd
}

func (a *assembler) add(d Download, file, python string) error {
	switch d.Format {
	case "zip", "wheel":
		return a.unzip(d, file)
	case "vcredist":
		return a.vcredist(d, file)
	case "tarxz":
		// Go has no xz decoder; the runtime installed earlier supplies one.
		cmd := helper(a.ctx, python, "-c",
			"import lzma,shutil,sys; shutil.copyfileobj(lzma.open(sys.argv[1]), sys.stdout.buffer, 1<<20)", file)
		out, err := cmd.StdoutPipe()
		if err != nil {
			return err
		}
		if err := cmd.Start(); err != nil {
			return err
		}
		err = a.untar(d, out)
		if err != nil {
			cmd.Process.Kill()
		}
		io.Copy(io.Discard, out)
		if werr := cmd.Wait(); err == nil {
			err = werr
		}
		return err
	}
	f, err := os.Open(file)
	if err != nil {
		return err
	}
	defer f.Close()
	if d.Format == "file" {
		if a.left -= d.Size; a.left < 0 {
			return errors.New("解壓後的大小超過清單記載")
		}
		f.Close()
		target, err := a.target(d.Dest)
		if err != nil {
			return err
		}
		return replaceFile(file, target)
	}
	z, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	return a.untar(d, z)
}

func (s *Source) fetchVerified(ctx context.Context, d Download, dest string, progress func(int64)) error {
	size, err := s.fetch(ctx, d.URL, dest, d.Size, progress)
	if err != nil {
		return fmt.Errorf("%s：%w", d.label(), err)
	}
	f, err := os.Open(dest)
	if err != nil {
		return err
	}
	hash := sha256.New()
	_, err = io.Copy(hash, f)
	f.Close()
	if err != nil {
		return err
	}
	if size != d.Size || hex.EncodeToString(hash.Sum(nil)) != d.SHA256 {
		os.Remove(dest)
		return fmt.Errorf("%s 的檢查碼不符，檔案可能損毀或遭竄改", d.label())
	}
	return nil
}

type assembly struct {
	ID   string `json:"id"`
	Done int    `json:"done"`
	Left int64  `json:"left"`
}

// assemble downloads a few files ahead and unpacks them in order. Progress survives interruption.
func (s *Source) assemble(ctx context.Context, c Component, cache, staging, python string, progress func(int64), ui *UI) error {
	for _, d := range c.Downloads {
		if strings.HasPrefix(d.URL, "http://") && !isLoopback(s.base) {
			return errors.New("元件清單含有不安全的下載網址")
		}
	}
	record := filepath.Join(staging, ".assembly")
	var st assembly
	if readJSON(record, &st) != nil || st.ID != c.SHA256 || st.Done > len(c.Downloads) {
		os.RemoveAll(staging)
		st = assembly{ID: c.SHA256, Left: c.InstalledSize}
		if err := writeJSON(record, st); err != nil {
			return err
		}
	}
	if err := os.MkdirAll(cache, 0o755); err != nil {
		return err
	}
	a := &assembler{ctx: ctx, root: staging, left: st.Left}

	var mu sync.Mutex
	got := make([]int64, len(c.Downloads))
	var sum int64
	for i := 0; i < st.Done; i++ {
		sum += c.Downloads[i].Size
	}
	report := func(i int, n int64) {
		mu.Lock()
		defer mu.Unlock()
		sum += n - got[i]
		got[i] = n
		progress(sum)
	}

	fctx, cancel := context.WithCancel(ctx)
	var wg sync.WaitGroup
	defer wg.Wait()
	defer cancel()
	done := make([]chan error, len(c.Downloads))
	for i := range done {
		done[i] = make(chan error, 1)
	}
	file := func(i int) string { return filepath.Join(cache, strconv.Itoa(i)) }
	slots := make(chan struct{}, 3)
	ahead := make(chan struct{}, 6)
	first := st.Done
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := first; i < len(c.Downloads); i++ {
			select {
			case ahead <- struct{}{}:
			case <-fctx.Done():
				return
			}
			slots <- struct{}{}
			wg.Add(1)
			go func() {
				defer wg.Done()
				defer func() { <-slots }()
				done[i] <- s.fetchVerified(fctx, c.Downloads[i], file(i), func(n int64) { report(i, n) })
			}()
		}
	}()

	for i := first; i < len(c.Downloads); i++ {
		d := c.Downloads[i]
		select {
		case err := <-done[i]:
			if err != nil {
				return err
			}
		case <-ctx.Done():
			return ctx.Err()
		}
		if err := a.add(d, file(i), python); err != nil {
			if ctx.Err() == nil {
				os.RemoveAll(staging)
			}
			return fmt.Errorf("無法安裝 %s：%w", d.label(), err)
		}
		if err := writeJSON(record, assembly{c.SHA256, i + 1, a.left}); err != nil {
			return err
		}
		os.Remove(file(i))
		<-ahead
	}
	if c.Compile {
		ui.progress("準備" + componentLabel(c.Name) + "，大約需要一分鐘")
		// Best effort: missing bytecode only slows startup.
		helper(ctx, pythonPath(staging), "-m", "compileall", "-q", "-j", "2", "--invalidation-mode", "unchecked-hash",
			filepath.Join(staging, filepath.FromSlash(sitePackages()))).Run()
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	return os.Remove(record)
}
