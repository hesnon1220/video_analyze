package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Set at build time. Empty means the "errors" path under defaultSource; "off" disables reporting.
var reportURL string

const reportNotice = "發生錯誤時會自動回報錯誤內容給維護者，不含金鑰與檔案路徑，可在設定頁關閉。"

type reportFrame struct {
	File     string `json:"file"`
	Function string `json:"function"`
	Line     int    `json:"line"`
}

type errorReport struct {
	Schema      int            `json:"schema"`
	ID          string         `json:"id"`
	Time        string         `json:"time"`
	Fingerprint string         `json:"fingerprint"`
	Source      string         `json:"source"`
	Level       string         `json:"level"`
	Kind        string         `json:"kind"`
	Message     string         `json:"message"`
	Where       string         `json:"where"`
	Frames      []reportFrame  `json:"frames"`
	Version     string         `json:"version"`
	Env         string         `json:"env"`
	Context     map[string]any `json:"context"`
}

// reporter shares its folder with the backend, which also delivers anything left in the queue.
type reporter struct {
	url, dir string
	roots    []string
	hw       Hardware
}

func reportEndpoint(configured, source, override string) string {
	target := configured
	switch {
	case override != "":
		// The command line may only point at a local test collector.
		if u, err := url.Parse(override); err != nil || !isLoopback(u) {
			return ""
		}
		target = override
	case target == "off":
		return ""
	case target == "" && source != "":
		// GitHub Releases only serves files and cannot receive reports.
		if u, err := url.Parse(source); err == nil && strings.EqualFold(u.Hostname(), "github.com") {
			return ""
		}
		target = strings.TrimRight(source, "/") + "/errors"
	}
	u, err := url.Parse(target)
	if target == "" || err != nil || u.Host == "" || u.User != nil {
		return ""
	}
	if u.Scheme != "https" && !(u.Scheme == "http" && isLoopback(u)) {
		return ""
	}
	return target
}

func newReporter(home, endpoint string) *reporter {
	if endpoint == "" {
		return nil
	}
	r := &reporter{url: endpoint, dir: filepath.Join(home, "state", "error-reports")}
	r.roots = []string{storageRoot(home), home}
	if h, err := os.UserHomeDir(); err == nil {
		r.roots = append(r.roots, h)
	}
	sort.SliceStable(r.roots, func(i, j int) bool { return len(r.roots[i]) > len(r.roots[j]) })
	return r
}

func (r *reporter) enabled() bool {
	if r == nil {
		return false
	}
	config := struct {
		Enabled *bool `json:"enabled"`
	}{}
	readJSON(filepath.Join(r.dir, "config.json"), &config)
	return config.Enabled == nil || *config.Enabled
}

var (
	reURL    = regexp.MustCompile(`https?://[^\s"'<>]+`)
	reSecret = regexp.MustCompile(`(?i)((?:api[_-]?key|token|secret|password|authorization|cookie)["']?\s*[:=]\s*)\S+`)
	reBearer = regexp.MustCompile(`(?i)bearer\s+\S+`)
	reWin    = regexp.MustCompile(`[A-Za-z]:[\\/][^\s"'<>|]*`)
	reUnix   = regexp.MustCompile(`(^|[\s"'(=：])/[^\s/"']+/[^\s"'<>]*`)
	reIP     = regexp.MustCompile(`\b\d{1,3}(\.\d{1,3}){3}(:\d+)?`)
	reLong   = regexp.MustCompile(`[A-Za-z0-9_-]{32,}`)
	reDigits = regexp.MustCompile(`\d+`)
	reFrame  = regexp.MustCompile(`^\s*File "(.+)", line (\d+), in (\S+)`)
	reExc    = regexp.MustCompile(`^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Fault)\w*)(?::\s*(.*))?$`)
	reQuoted = regexp.MustCompile(`'[^'\n]*'|"[^"\n]*"`)
)

func clip(s string, n int) string {
	s = strings.ToValidUTF8(s, "")
	if runes := []rune(s); len(runes) > n {
		return string(runes[:n])
	}
	return s
}

func (r *reporter) scrub(s string) string {
	s = reURL.ReplaceAllString(s, "<url>")
	s = reBearer.ReplaceAllString(s, "Bearer <secret>")
	s = reSecret.ReplaceAllString(s, "${1}<secret>")
	for _, root := range r.roots {
		if len(root) > 3 {
			s = regexp.MustCompile(`(?i)`+regexp.QuoteMeta(root)+`(?:[\\/][^\s"'<>|]*)?`).ReplaceAllString(s, "<path>")
		}
	}
	s = reWin.ReplaceAllString(s, "<path>")
	s = reUnix.ReplaceAllString(s, "${1}<path>")
	s = reLong.ReplaceAllString(s, "<id>")
	s = reIP.ReplaceAllString(s, "<ip>")
	return clip(strings.TrimSpace(s), 1500)
}

func modulePath(p string) string {
	p = strings.ReplaceAll(p, `\`, "/")
	for _, marker := range []string{"/site-packages/", "/src/auto_amv/"} {
		if i := strings.LastIndex(p, marker); i >= 0 {
			if marker == "/src/auto_amv/" {
				return p[i+len("/src/"):]
			}
			return p[i+len(marker):]
		}
	}
	return p[strings.LastIndex(p, "/")+1:]
}

// crashDetails keeps the traceback of a dead backend and drops the rest of its log.
func (r *reporter) crashDetails(logPath string) (kind, message string, frames []reportFrame) {
	b, _ := os.ReadFile(logPath)
	if len(b) > 64<<10 {
		b = b[len(b)-64<<10:]
	}
	lines := strings.Split(strings.ReplaceAll(string(b), "\r", ""), "\n")
	var current []reportFrame
	for _, line := range lines {
		switch {
		case strings.HasPrefix(line, "Traceback "):
			current = nil
		case reFrame.MatchString(line):
			m := reFrame.FindStringSubmatch(line)
			n, _ := strconv.Atoi(m[2])
			current = append(current, reportFrame{modulePath(m[1]), m[3], n})
		case reExc.MatchString(line):
			m := reExc.FindStringSubmatch(line)
			kind, frames = m[1], current
			message = r.scrub(reQuoted.ReplaceAllString(m[2], "'…'"))
		case strings.HasPrefix(line, "Fatal Python error"):
			kind, message = "FatalPythonError", r.scrub(line)
		}
	}
	if len(frames) > 40 {
		frames = frames[len(frames)-40:]
	}
	return
}

func (r *reporter) report(kind, where, message string, frames []reportFrame, cur Current) {
	if !r.enabled() {
		return
	}
	key := kind + "\n" + where + "\n"
	if len(frames) > 0 {
		for _, f := range frames[max(0, len(frames)-5):] {
			key += f.File + ":" + f.Function + "\n"
		}
	} else {
		key += reDigits.ReplaceAllString(message, "0")
	}
	sum := sha256.Sum256([]byte(key))
	mark := hex.EncodeToString(sum[:8])

	seenFile := filepath.Join(r.dir, "launcher-seen.json")
	seen := map[string]int64{}
	readJSON(seenFile, &seen)
	now := time.Now().Unix()
	for k, at := range seen {
		if now-at > 6*3600 {
			delete(seen, k)
		}
	}
	if _, dup := seen[mark]; dup || len(seen) >= 20 {
		return
	}
	seen[mark] = now
	writeJSON(seenFile, seen)

	id := make([]byte, 16)
	rand.Read(id)
	info := map[string]any{"os": r.hw.OS.Name, "arch": runtime.GOARCH, "launcher": version,
		"cpus": r.hw.CPU.Logical, "memory_gb": r.hw.Memory.Total / gib, "disk_free_gb": r.hw.Disk.Free / gib}
	if r.hw.OS.Display != "" {
		info["display"] = r.hw.OS.Display
	}
	if r.hw.OS.Glibc != "" {
		info["glibc"] = r.hw.OS.Glibc
	}
	if cur.Runtime != "" {
		info["runtime"] = cur.Runtime
	}
	var gpus []string
	for _, g := range r.hw.GPUs {
		gpus = append(gpus, strings.TrimSpace(g.Name+" "+g.Driver))
	}
	if len(gpus) > 0 {
		info["gpu_model"] = clip(strings.Join(gpus, ", "), 160)
	}
	app := cur.App
	if app == "" {
		app = "launcher-" + version
	}
	if frames == nil {
		frames = []reportFrame{}
	}
	rep := errorReport{1, hex.EncodeToString(id), time.Now().UTC().Format(time.RFC3339), mark,
		"launcher", "error", kind, message, where, frames, app, "desktop", info}
	queue := filepath.Join(r.dir, "queue")
	if old, _ := filepath.Glob(filepath.Join(queue, "*.json")); len(old) >= 50 {
		os.Remove(old[0])
	}
	writeJSON(filepath.Join(queue, fmt.Sprintf("%020d-%s.json", time.Now().UnixNano(), rep.ID[:8])), rep)
	writeJSON(filepath.Join(r.dir, "last.json"), rep)
	r.flush()
}

func (r *reporter) failure(kind, where string, err error, cur Current) {
	if r.enabled() {
		r.report(kind, where, r.scrub(err.Error()), nil, cur)
	}
}

func (r *reporter) crash(code int, logPath string, cur Current) {
	if !r.enabled() {
		return
	}
	kind, message, frames := r.crashDetails(logPath)
	if kind == "" {
		kind = "BackendExit"
	}
	r.report(kind, "backend exited", fmt.Sprintf("exit code %d: %s", code, message), frames, cur)
}

// flush makes one short attempt so that a dead collector cannot hold up the user.
func (r *reporter) flush() {
	if !r.enabled() {
		return
	}
	files, _ := filepath.Glob(filepath.Join(r.dir, "queue", "*.json"))
	client := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	for _, f := range files {
		body, err := os.ReadFile(f)
		if err != nil || !json.Valid(body) {
			continue
		}
		req, err := http.NewRequestWithContext(ctx, "POST", r.url, bytes.NewReader(body))
		if err != nil {
			return
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("User-Agent", "AutoAMV-Launcher/"+version)
		resp, err := client.Do(req)
		if err != nil {
			return
		}
		resp.Body.Close()
		switch s := resp.StatusCode; {
		case s >= 200 && s < 300, s == 400, s == 413, s == 422:
			os.Remove(f)
		default:
			return
		}
	}
}
