package main

import (
	"archive/zip"
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"
)

type Manifest struct {
	Version     string `json:"version"`
	Channel     string `json:"channel"`
	MinLauncher string `json:"min_launcher"`
	PublishedAt string `json:"published_at,omitempty"`
	DataSchema  int    `json:"data_schema,omitempty"`
	Notes       string `json:"notes,omitempty"`
	// Kept apart from Components so that older launchers ignore it.
	Launchers  map[string]LauncherFile `json:"launchers,omitempty"`
	Components []Component             `json:"components"`
}

type Component struct {
	Name          string   `json:"name"`
	ID            string   `json:"id"`
	Platform      string   `json:"platform"`
	Size          int64    `json:"size"`
	InstalledSize int64    `json:"installed_size"`
	SHA256        string   `json:"sha256"`
	Parts         []string `json:"parts,omitempty"`
	// Downloads assemble the component on this machine, mostly from upstream publishers.
	Downloads []Download `json:"downloads,omitempty"`
	// Compile precompiles Python sources after assembly.
	Compile bool `json:"compile,omitempty"`
}

type Current struct {
	App     string `json:"app"`
	Runtime string `json:"runtime"`
	Tools   string `json:"tools"`
}

var (
	safeID   = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`)
	safePart = regexp.MustCompile(`^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$`)
	hexSum   = regexp.MustCompile(`^[0-9a-f]{64}$`)
)

func platformName() string {
	if runtime.GOOS == "windows" {
		return "windows-x64"
	}
	return "linux-x64"
}

func (m *Manifest) find(name string) (Component, bool) {
	for _, c := range m.Components {
		if c.Name == name && (c.Platform == platformName() || c.Platform == "any") {
			return c, true
		}
	}
	return Component{}, false
}

func (m *Manifest) needsNewerLauncher() bool {
	return m.MinLauncher != "" && !versionAtLeast(version, m.MinLauncher)
}

func (m *Manifest) validate() error {
	if m.needsNewerLauncher() {
		return fmt.Errorf("這個啟動程式太舊，請重新下載 %s 以上的版本", m.MinLauncher)
	}
	for _, c := range m.Components {
		if !safeID.MatchString(c.ID) || !hexSum.MatchString(c.SHA256) || c.Size <= 0 || c.InstalledSize <= 0 || (len(c.Parts) == 0) == (len(c.Downloads) == 0) {
			return fmt.Errorf("元件清單內容不正確：%s", c.Name)
		}
		var total int64
		for _, d := range c.Downloads {
			if !d.valid() {
				return fmt.Errorf("元件清單內容不正確：%s", c.Name)
			}
			total += d.Size
		}
		if len(c.Downloads) > 0 && total != c.Size {
			return fmt.Errorf("元件清單內容不正確：%s", c.Name)
		}
		for _, p := range c.Parts {
			if !safePart.MatchString(p) || path.Clean(p) != p || strings.HasPrefix(p, "..") {
				return fmt.Errorf("元件清單含有不允許的路徑")
			}
		}
	}
	return nil
}

// choose returns the components to install, falling back to the CPU runtime.
func (m *Manifest) choose(want string) ([]Component, string, error) {
	rt, ok := m.find(want)
	if !ok && want == runtimeCUDA {
		want = runtimeCPU
		rt, ok = m.find(want)
	}
	if !ok {
		return nil, "", fmt.Errorf("下載來源沒有提供 %s", runtimeLabel(want))
	}
	// The runtime comes first because its Python unpacks some later downloads.
	list := []Component{rt}
	for _, name := range []string{"app", "tools", "models"} {
		var c Component
		if name == "models" {
			c, ok = m.models(want)
		} else {
			c, ok = m.find(name)
		}
		if !ok {
			return nil, "", fmt.Errorf("下載來源缺少元件 %s", name)
		}
		list = append(list, c)
	}
	return list, want, nil
}

// models returns the model set for a runtime. Newer manifests carry "models-cpu" and
// "models-cuda", older ones a single "models". The result is always named "models".
func (m *Manifest) models(kind string) (Component, bool) {
	c, ok := m.find("models-" + strings.TrimPrefix(kind, "runtime-"))
	if !ok {
		c, ok = m.find("models")
	}
	if ok {
		c.Name = "models"
	}
	return c, ok
}

// spaceNeeded covers every unpacked component plus the largest archive held during unpacking.
func spaceNeeded(list []Component) uint64 {
	var total, largest int64
	for _, c := range list {
		total += c.InstalledSize
		if len(c.Downloads) == 0 {
			largest = max(largest, c.Size)
		}
		for _, d := range c.Downloads {
			largest = max(largest, d.Size)
		}
	}
	return uint64(total + largest + gib/2)
}

type Source struct {
	base   *url.URL
	keys   []ed25519.PublicKey
	client *http.Client
	retry  time.Duration
}

func isLoopback(u *url.URL) bool {
	ip := net.ParseIP(u.Hostname())
	return ip != nil && ip.IsLoopback()
}

func newSource(raw, keys string) (*Source, error) {
	u, err := url.Parse(strings.TrimRight(raw, "/") + "/")
	if err != nil || u.Host == "" || u.User != nil {
		return nil, errors.New("下載來源網址不正確")
	}
	if u.Scheme != "https" && !(u.Scheme == "http" && isLoopback(u)) {
		return nil, errors.New("下載來源必須使用 HTTPS")
	}
	s := &Source{base: u, retry: 2 * time.Second}
	for _, k := range strings.FieldsFunc(keys, func(r rune) bool { return r == ',' }) {
		key, err := base64.StdEncoding.DecodeString(k)
		if err != nil || len(key) != ed25519.PublicKeySize {
			return nil, errors.New("內建的驗證金鑰不正確")
		}
		s.keys = append(s.keys, key)
	}
	// Unsigned lists are only acceptable from a local test server.
	if len(s.keys) == 0 && !isLoopback(u) {
		return nil, errors.New("這個啟動程式沒有內建驗證金鑰，不能從網路下載元件")
	}
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.ResponseHeaderTimeout = 30 * time.Second
	s.client = &http.Client{Transport: transport, CheckRedirect: func(r *http.Request, via []*http.Request) error {
		if len(via) > 5 {
			return errors.New("轉址次數過多")
		}
		if r.URL.Scheme != "https" && !(r.URL.Scheme == "http" && isLoopback(r.URL) && isLoopback(u) && via[0].URL.Scheme == "http") {
			return errors.New("拒絕不安全的轉址")
		}
		return nil
	}}
	return s, nil
}

func (s *Source) get(ctx context.Context, name string, offset int64) (*http.Response, error) {
	target := s.base.String() + name
	if strings.Contains(name, "://") {
		target = name
	}
	req, err := http.NewRequestWithContext(ctx, "GET", target, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "AutoAMV-Launcher/"+version)
	req.Header.Set("Accept-Encoding", "identity")
	if offset > 0 {
		req.Header.Set("Range", "bytes="+strconv.FormatInt(offset, 10)+"-")
	}
	return s.client.Do(req)
}

func (s *Source) small(ctx context.Context, name string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	resp, err := s.get(ctx, name, 0)
	if err != nil {
		return nil, fmt.Errorf("無法連線到下載來源：%w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return nil, statusError(resp.StatusCode)
	}
	return io.ReadAll(io.LimitReader(resp.Body, 4<<20))
}

type statusError int

func (e statusError) Error() string { return fmt.Sprintf("下載來源回應錯誤（%d）", int(e)) }

func (s *Source) trusted(body []byte, signature string) bool {
	sig, _ := base64.StdEncoding.DecodeString(strings.TrimSpace(signature))
	valid := false
	for _, k := range s.keys {
		valid = valid || ed25519.Verify(k, body, sig)
	}
	return valid
}

func (s *Source) manifest(ctx context.Context) (*Manifest, error) {
	m, err := s.signedManifest(ctx)
	if err != nil {
		return nil, err
	}
	return m, m.validate()
}

// signedManifest verifies the signature but leaves validation to the caller.
func (s *Source) signedManifest(ctx context.Context) (*Manifest, error) {
	body, err := s.small(ctx, "manifest.json")
	if err != nil {
		return nil, err
	}
	if len(s.keys) > 0 {
		raw, err := s.small(ctx, "manifest.json.sig")
		if err != nil {
			return nil, err
		}
		if !s.trusted(body, string(raw)) {
			return nil, errors.New("元件清單的簽章不正確，已停止下載")
		}
	}
	var m Manifest
	if err := json.Unmarshal(body, &m); err != nil {
		return nil, errors.New("無法讀取元件清單")
	}
	return &m, nil
}

type permanent struct{ error }

// fetch downloads one part, resuming from whatever an earlier attempt left behind.
func (s *Source) fetch(ctx context.Context, name, dest string, limit int64, progress func(int64)) (int64, error) {
	if info, err := os.Stat(dest); err == nil {
		progress(info.Size())
		return info.Size(), nil
	}
	partial := dest + ".part"
	var err error
	for attempt := 0; attempt < 6; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return 0, ctx.Err()
			case <-time.After(s.retry * time.Duration(attempt)):
			}
		}
		var size, gained int64
		size, gained, err = s.fetchOnce(ctx, name, partial, limit, progress)
		if err == nil {
			return size, replaceFile(partial, dest)
		}
		var stop permanent
		if errors.As(err, &stop) || ctx.Err() != nil {
			return 0, err
		}
		if gained > 1<<20 {
			attempt = 0
		}
	}
	return 0, fmt.Errorf("下載中斷，下次啟動會從中斷處繼續：%w", err)
}

func (s *Source) fetchOnce(ctx context.Context, name, partial string, limit int64, progress func(int64)) (int64, int64, error) {
	var offset int64
	if info, err := os.Stat(partial); err == nil {
		offset = info.Size()
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stall := time.AfterFunc(60*time.Second, cancel)
	defer stall.Stop()

	resp, err := s.get(ctx, name, offset)
	if err != nil {
		return 0, 0, err
	}
	defer resp.Body.Close()
	total := int64(-1)
	switch resp.StatusCode {
	case 200:
		offset, total = 0, resp.ContentLength
	case 206:
		var start int64
		if _, err := fmt.Sscanf(resp.Header.Get("Content-Range"), "bytes %d-%d/%d", &start, new(int64), &total); err != nil || start != offset {
			os.Remove(partial)
			return 0, 0, errors.New("續傳範圍不正確")
		}
	case 416:
		if strings.HasSuffix(resp.Header.Get("Content-Range"), "/"+strconv.FormatInt(offset, 10)) && offset > 0 {
			progress(offset)
			return offset, 0, nil
		}
		os.Remove(partial)
		return 0, 0, errors.New("續傳位置失效")
	default:
		err := fmt.Errorf("下載來源回應錯誤（%d）", resp.StatusCode)
		if resp.StatusCode >= 400 && resp.StatusCode < 500 && resp.StatusCode != 408 && resp.StatusCode != 429 {
			return 0, 0, permanent{err}
		}
		return 0, 0, err
	}
	if total > limit {
		return 0, 0, permanent{errors.New("下載的檔案比清單記載的大")}
	}
	flags := os.O_CREATE | os.O_WRONLY
	if offset == 0 {
		flags |= os.O_TRUNC
	} else {
		flags |= os.O_APPEND
	}
	f, err := os.OpenFile(partial, flags, 0o644)
	if err != nil {
		return 0, 0, permanent{err}
	}
	defer f.Close()
	buf := make([]byte, 256<<10)
	size := offset
	progress(size)
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			stall.Reset(60 * time.Second)
			if size+int64(n) > limit {
				return 0, 0, permanent{errors.New("下載的檔案比清單記載的大")}
			}
			if _, werr := f.Write(buf[:n]); werr != nil {
				return 0, 0, permanent{fmt.Errorf("無法寫入下載檔：%w", werr)}
			}
			size += int64(n)
			progress(size)
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return size, size - offset, rerr
		}
	}
	if total >= 0 && size != total {
		return size, size - offset, io.ErrUnexpectedEOF
	}
	return size, size - offset, f.Close()
}

// joined exposes consecutive part files as one archive.
type joined struct {
	files []*os.File
	sizes []int64
	total int64
}

func (j *joined) ReadAt(p []byte, off int64) (int, error) {
	done := 0
	for i, f := range j.files {
		if done == len(p) {
			break
		}
		if off >= j.sizes[i] {
			off -= j.sizes[i]
			continue
		}
		n := min(int64(len(p)-done), j.sizes[i]-off)
		read, err := f.ReadAt(p[done:done+int(n)], off)
		done += read
		if int64(read) < n {
			return done, err
		}
		off = 0
	}
	if done < len(p) {
		return done, io.EOF
	}
	return done, nil
}

func (j *joined) Close() {
	for _, f := range j.files {
		f.Close()
	}
}

func (s *Source) download(ctx context.Context, c Component, dir string, progress func(int64)) (*joined, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	j := &joined{}
	hash := sha256.New()
	for i, part := range c.Parts {
		dest := filepath.Join(dir, strconv.Itoa(i))
		base := j.total
		size, err := s.fetch(ctx, part, dest, c.Size-base, func(n int64) { progress(base + n) })
		if err != nil {
			j.Close()
			return nil, err
		}
		f, err := os.Open(dest)
		if err != nil {
			j.Close()
			return nil, err
		}
		j.files, j.sizes, j.total = append(j.files, f), append(j.sizes, size), j.total+size
		if _, err := io.Copy(hash, f); err != nil {
			j.Close()
			return nil, err
		}
	}
	if j.total != c.Size || hex.EncodeToString(hash.Sum(nil)) != c.SHA256 {
		j.Close()
		os.RemoveAll(dir)
		return nil, fmt.Errorf("元件 %s 的檢查碼不符，檔案可能損毀或遭竄改", c.Name)
	}
	return j, nil
}

func inside(root, target string) bool {
	rel, err := filepath.Rel(root, target)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) && !filepath.IsAbs(rel)
}

// unpack extracts a zip archive without leaving root or exceeding the declared size.
func unpack(ctx context.Context, r io.ReaderAt, size int64, root string, limit int64) error {
	z, err := zip.NewReader(r, size)
	if err != nil {
		return fmt.Errorf("無法開啟元件壓縮檔：%w", err)
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		return err
	}
	type link struct{ at, to string }
	var links []link
	left := limit
	for _, f := range z.File {
		if err := ctx.Err(); err != nil {
			return err
		}
		name := strings.TrimSuffix(f.Name, "/")
		local := filepath.FromSlash(name)
		if strings.ContainsAny(name, "\\:") || !filepath.IsLocal(local) {
			return fmt.Errorf("壓縮檔含有不允許的路徑：%s", f.Name)
		}
		target := filepath.Join(root, local)
		mode := f.Mode()
		if mode.IsDir() {
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			return err
		}
		in, err := f.Open()
		if err != nil {
			return err
		}
		if mode&os.ModeSymlink != 0 {
			to, err := io.ReadAll(io.LimitReader(in, 4096))
			in.Close()
			if err != nil {
				return err
			}
			dest := filepath.FromSlash(string(to))
			if runtime.GOOS == "windows" || filepath.IsAbs(dest) || !inside(root, filepath.Join(filepath.Dir(target), dest)) {
				return fmt.Errorf("壓縮檔含有不允許的連結：%s", f.Name)
			}
			links = append(links, link{target, dest})
			continue
		}
		if !mode.IsRegular() {
			in.Close()
			return fmt.Errorf("壓縮檔含有不支援的檔案：%s", f.Name)
		}
		perm := os.FileMode(0o644)
		if mode&0o111 != 0 {
			perm = 0o755
		}
		out, err := os.OpenFile(target, os.O_CREATE|os.O_EXCL|os.O_WRONLY, perm)
		if err != nil {
			in.Close()
			return err
		}
		n, err := io.Copy(out, io.LimitReader(in, left+1))
		in.Close()
		if cerr := out.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return err
		}
		if left -= n; left < 0 {
			return errors.New("解壓後的大小超過清單記載")
		}
	}
	// Links come last so no file is ever written through one.
	for _, l := range links {
		if err := os.Symlink(l.to, l.at); err != nil {
			return err
		}
	}
	real, err := filepath.EvalSymlinks(root)
	if err != nil {
		return err
	}
	for _, l := range links {
		resolved, err := filepath.EvalSymlinks(l.at)
		if err != nil || !inside(real, resolved) {
			return errors.New("壓縮檔含有無效或指向外部的連結")
		}
	}
	return nil
}

func componentDir(home, models string, c Component) string {
	switch c.Name {
	case "models":
		return models
	case runtimeCPU, runtimeCUDA:
		return filepath.Join(home, "components", "runtime", c.ID)
	}
	return filepath.Join(home, "components", c.Name, c.ID)
}

func installed(dir string, c Component) bool {
	b, err := os.ReadFile(filepath.Join(dir, ".installed"))
	return err == nil && string(b) == c.SHA256
}

func pending(home, models string, list []Component) []Component {
	var out []Component
	for _, c := range list {
		if !installed(componentDir(home, models, c), c) {
			out = append(out, c)
		}
	}
	return out
}

func currentOf(list []Component) Current {
	var cur Current
	for _, c := range list {
		switch c.Name {
		case "app":
			cur.App = c.ID
		case "tools":
			cur.Tools = c.ID
		case runtimeCPU, runtimeCUDA:
			cur.Runtime = c.ID
		}
	}
	return cur
}

// stage downloads and unpacks one component into staging.
func (s *Source) stage(ctx context.Context, c Component, cache, staging, python string, progress func(int64), ui *UI) error {
	var err error
	if len(c.Downloads) > 0 {
		if err = s.assemble(ctx, c, cache, staging, python, progress, ui); err != nil {
			return err
		}
	} else {
		var archive *joined
		if archive, err = s.download(ctx, c, cache, progress); err != nil {
			return err
		}
		ui.progress("解開" + componentLabel(c.Name))
		os.RemoveAll(staging)
		err = unpack(ctx, archive, archive.total, staging, c.InstalledSize)
		archive.Close()
	}
	if err == nil {
		err = os.WriteFile(filepath.Join(staging, ".installed"), []byte(c.SHA256), 0o644)
	}
	if err != nil {
		os.RemoveAll(staging)
	}
	return err
}

func install(ctx context.Context, s *Source, home, models string, list []Component, ui *UI) error {
	root := storageRoot(home)
	updates := filepath.Join(root, "updates")
	cur := currentOf(list)
	for _, c := range list {
		dir := componentDir(root, models, c)
		if installed(dir, c) {
			continue
		}
		cache := filepath.Join(updates, c.SHA256[:16])
		last := time.Time{}
		label := componentLabel(c.Name)
		progress := func(n int64) {
			if time.Since(last) > 2*time.Second || n == c.Size {
				last = time.Now()
				ui.progress(fmt.Sprintf("下載%s：%d%%（%.0f / %.0f MB）", label, n*100/c.Size, float64(n)/(1<<20), float64(c.Size)/(1<<20)))
			}
		}
		staging := dir + ".staging"
		python := pythonPath(filepath.Join(root, "components", "runtime", cur.Runtime))
		if err := s.stage(ctx, c, cache, staging, python, progress, ui); err != nil {
			return err
		}
		if c.Name == "models" {
			if _, statErr := os.Stat(dir); statErr == nil {
				if err := mergeInto(staging, dir); err != nil {
					return err
				}
				os.RemoveAll(staging)
				os.RemoveAll(cache)
				continue
			}
		}
		os.RemoveAll(dir)
		if err := replaceFile(staging, dir); err != nil {
			return err
		}
		os.RemoveAll(cache)
	}
	os.Remove(updates)
	return writeJSON(filepath.Join(home, "state", "current.json"), cur)
}

func componentLabel(name string) string {
	switch name {
	case "app":
		return "主程式"
	case "tools":
		return "影音工具與視窗"
	case "models":
		return "分析模型"
	}
	return "執行環境"
}

// mergeInto keeps models the user already downloaded.
func mergeInto(from, to string) error {
	entries, err := os.ReadDir(from)
	if err != nil {
		return err
	}
	// The marker goes last, so an interrupted merge is not taken for a finished one.
	if len(entries) > 0 && entries[0].Name() == ".installed" {
		entries = append(entries[1:], entries[0])
	}
	for _, e := range entries {
		src, dst := filepath.Join(from, e.Name()), filepath.Join(to, e.Name())
		if info, err := os.Stat(dst); err == nil && info.IsDir() && e.IsDir() {
			if err := mergeInto(src, dst); err != nil {
				return err
			}
			continue
		}
		os.RemoveAll(dst)
		if err := replaceFile(src, dst); err != nil {
			return err
		}
	}
	return nil
}

// replaceFile waits out brief locks held by antivirus software.
func replaceFile(from, to string) error {
	var err error
	for i := 0; i < 20; i++ {
		if err = os.Rename(from, to); err == nil || runtime.GOOS != "windows" {
			return err
		}
		time.Sleep(250 * time.Millisecond)
	}
	return err
}

func writeJSON(file string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(file), 0o755); err != nil {
		return err
	}
	tmp := file + ".tmp"
	if err := os.WriteFile(tmp, append(b, '\n'), 0o644); err != nil {
		return err
	}
	return replaceFile(tmp, file)
}

func readJSON(file string, v any) error {
	b, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}
