package main

import (
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestVersions(t *testing.T) {
	order := []string{"3.9.9", "4.0.0-alpha.2", "4.0.0-alpha.10", "4.0.0-beta.1", "4.0.0-rc.1", "4.0.0", "4.0.1", "4.10.0", "10.0.0"}
	for i := 1; i < len(order); i++ {
		if !newer(order[i], order[i-1]) || newer(order[i-1], order[i]) {
			t.Errorf("%s should follow %s", order[i], order[i-1])
		}
	}
	for _, bad := range []string{"", "4.0", "v4.0.0", "4.0.0-", "../4.0.0", "4.0.0-a/b"} {
		if _, ok := parseVersion(bad); ok {
			t.Error("accepted", bad)
		}
	}
}

func feedOf(versions ...string) *Feed {
	f := &Feed{Kind: feedKind, Serial: 100}
	for _, v := range versions {
		f.Releases = append(f.Releases, FeedRelease{v})
	}
	return f
}

func TestPick(t *testing.T) {
	for _, c := range []struct {
		cur, list, want string
		auto            bool
	}{
		{"4.0.0", "4.0.0 3.0.0", "", false},
		{"4.0.0", "4.0.1 4.1.0", "4.1.0", false},
		{"4.0.0", "4.1.0 5.0.2 5.0.0", "5.0.2", true},
		{"4.0.0", "5.0.0-beta.1", "", false},
		{"4.0.0", "4.0.1 5.0.0-beta.1", "4.0.1", false},
		{"4.0.0-alpha.3", "4.0.0-alpha.2 4.0.0-alpha.4", "4.0.0-alpha.4", true},
		{"4.0.0-alpha.3", "4.0.0-beta.1 4.0.0", "4.0.0", true},
		{"4.0.0-alpha.3", "4.0.0-alpha.2", "", false},
	} {
		got, auto := feedOf(strings.Fields(c.list)...).pick(c.cur)
		if got != c.want || auto != c.auto {
			t.Errorf("%s from %s: got %q %v", c.cur, c.list, got, auto)
		}
	}
}

type host struct {
	t     *testing.T
	mu    sync.Mutex
	files map[string][]byte
	hits  map[string]int
	key   ed25519.PrivateKey
	src   *Source
	feed  *Feed
}

func newHost(t *testing.T) *host {
	pub, priv, _ := ed25519.GenerateKey(nil)
	h := &host{t: t, files: map[string][]byte{}, hits: map[string]int{}, key: priv, feed: feedOf()}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h.mu.Lock()
		defer h.mu.Unlock()
		name := strings.TrimPrefix(r.URL.Path, "/dl/")
		h.hits[name]++
		body, ok := h.files[name]
		if !ok {
			http.NotFound(w, r)
			return
		}
		w.Write(body)
	}))
	t.Cleanup(srv.Close)
	s, err := newSource(srv.URL+"/dl/v4.0.0", base64.StdEncoding.EncodeToString(pub))
	if err != nil {
		t.Fatal(err)
	}
	s.retry = time.Millisecond
	h.src = s.parent()
	return h
}

func (h *host) put(name string, body []byte) {
	h.mu.Lock()
	h.files[name] = body
	h.mu.Unlock()
}

func (h *host) sign(b []byte) string {
	return base64.StdEncoding.EncodeToString(ed25519.Sign(h.key, b))
}

func (h *host) publishFeed() {
	h.feed.Serial++
	body, _ := json.Marshal(h.feed)
	e, _ := json.Marshal(envelope{base64.StdEncoding.EncodeToString(body), h.sign(body)})
	h.put(feedPath, e)
}

func (h *host) manifest(v string, change func(*Manifest)) Manifest {
	m := Manifest{Version: v, DataSchema: 1, Notes: "notes " + v}
	add := func(name, id, file, body string) {
		z := archive(h.t, map[string][]byte{file: []byte(body)})
		h.put("v"+v+"/"+name, z)
		m.Components = append(m.Components, component(name, id, z, name))
	}
	add("app", v, "main/src/auto_amv/desktop/updates.py", v)
	add("tools", "t1", "tool", "tool")
	add("models", "m1", "model", "model")
	add(runtimeCPU, "cpu-1", "bin/python3", "py")
	if change != nil {
		change(&m)
	}
	body, _ := json.Marshal(m)
	h.put("v"+v+"/manifest.json", body)
	h.put("v"+v+"/manifest.json.sig", []byte(h.sign(body)))
	h.feed.Releases = append(h.feed.Releases, FeedRelease{v})
	h.publishFeed()
	return m
}

func setup(t *testing.T, v string) (*host, string, Current) {
	h := newHost(t)
	home := t.TempDir()
	m := h.manifest(v, nil)
	list, _, _ := m.choose(runtimeCPU)
	if err := install(context.Background(), h.src.release(v), home, location(home, "models"), list, &UI{}); err != nil {
		t.Fatal(err)
	}
	cur := currentOf(list)
	recordInstall(home, &m, cur)
	put(t, filepath.Join(outputDir(home), "settings", "runtime.json"), `{"a":1}`)
	put(t, filepath.Join(outputDir(home), "jobs", "j1", "input", "mine.json"), `{}`)
	return h, home, cur
}

func check(t *testing.T, h *host, home string, action string) *Updater {
	t.Helper()
	cur, _ := ready(home)
	u := newUpdater(home, h.src, cur)
	u.sync(loadUpdates(home))
	if err := u.handle(context.Background(), updateCommand{Action: action}); err != nil {
		t.Fatal(err)
	}
	return u
}

func upgrade(t *testing.T, home string) Current {
	t.Helper()
	cur, _ := ready(home)
	j, err := nextUpdate(home, filepath.Join(home, "exe"), cur)
	if err != nil || j == nil {
		t.Fatal("nothing applied", err)
	}
	if err := commitUpdate(home, j); err != nil {
		t.Fatal(err)
	}
	cur, _ = ready(home)
	return cur
}

func TestUpdateFlow(t *testing.T) {
	h, home, cur := setup(t, "4.0.0")
	h.manifest("4.1.0", nil)
	if u := check(t, h, home, "auto"); u.status.State != "available" || u.status.Offer.Automatic || u.status.Offer.Size == 0 {
		t.Fatalf("minor release: %+v", u.status)
	}
	h.manifest("5.0.0", nil)
	if u := check(t, h, home, "auto"); u.status.State != "ready" || u.status.Offer.Version != "5.0.0" {
		t.Fatalf("major release: %+v", u.status)
	}
	if h.hits["v5.0.0/tools"] != 0 || h.hits["v5.0.0/models"] != 0 {
		t.Error("downloaded unchanged components")
	}
	if now, _ := ready(home); now != cur {
		t.Error("switched before restart")
	}

	job := filepath.Join(outputDir(home), "jobs", "j1", "job.json")
	put(t, job, `{"status":"running"}`)
	if j, _ := nextUpdate(home, "", cur); j != nil || loadUpdates(home).Notice.Kind != "deferred" {
		t.Error("applied with unfinished work")
	}
	put(t, job, `{"status":"succeeded"}`)

	cur = upgrade(t, home)
	if cur.App != "5.0.0" {
		t.Fatal(cur)
	}
	if exists(filepath.Join(backupDir(home, "before-5.0.0"), "jobs", "j1", "input")) {
		t.Error("backed up uploaded material")
	}
	h.manifest("6.0.0", nil)
	check(t, h, home, "auto")
	cur = upgrade(t, home)
	cleanUpdates(home, false)
	if exists(filepath.Join(home, "components", "app", "4.0.0")) || !exists(filepath.Join(home, "components", "app", "5.0.0")) {
		t.Error("cleanup kept the wrong versions")
	}
	if exists(backupDir(home, "before-5.0.0")) || exists(filepath.Join(home, "updates")) {
		t.Error("leftovers")
	}

	writeJSON(stateFile(home, "update-request.json"), updateCommand{Action: "rollback"})
	if cur = upgrade(t, home); cur.App != "5.0.0" {
		t.Fatal("rollback", cur)
	}
	h.manifest("6.1.0", nil)
	if u := check(t, h, home, "auto"); u.status.State != "available" || !u.status.Paused {
		t.Fatalf("not paused: %+v", u.status)
	}
	h.manifest("7.0.0", nil)
	if u := check(t, h, home, "auto"); u.status.State != "ready" {
		t.Fatalf("next major: %+v", u.status)
	}
}

func TestUpdateModes(t *testing.T) {
	h, home, cur := setup(t, "4.0.0-alpha.3")
	h.manifest("4.0.0-alpha.4", nil)
	mode := stateFile(home, "update-settings.json")
	put(t, mode, `{"mode":"manual"}`)
	if u := check(t, h, home, "auto"); u.status.State != "idle" || u.status.Offer != nil {
		t.Errorf("manual: %+v", u.status)
	}
	if u := check(t, h, home, "check"); u.status.State != "available" {
		t.Errorf("manual check: %+v", u.status)
	}
	put(t, mode, `{"mode":"notify"}`)
	if u := check(t, h, home, "auto"); u.status.State != "available" {
		t.Errorf("notify: %+v", u.status)
	}
	if u := check(t, h, home, "download"); u.status.State != "ready" {
		t.Errorf("download: %+v", u.status)
	}
	if j, _ := nextUpdate(home, "", cur); j == nil {
		t.Error("requested update not applied")
	}
}

func TestUpdateRejects(t *testing.T) {
	h, home, cur := setup(t, "4.0.0")
	check(t, h, home, "auto")
	old := h.files[feedPath]
	h.manifest("5.0.0", nil)
	good := h.files[feedPath]
	u := newUpdater(home, h.src, cur)
	try := func(what string) {
		t.Helper()
		if err := u.handle(context.Background(), updateCommand{Action: "auto"}); err == nil {
			t.Error("accepted", what)
		}
		if loadUpdates(home).Staged != nil {
			t.Fatal("staged", what)
		}
	}
	body, _ := json.Marshal(feedOf("9.0.0"))
	forged, _ := json.Marshal(envelope{base64.StdEncoding.EncodeToString(body), h.sign([]byte("x"))})
	h.put(feedPath, forged)
	try("forged feed")
	h.put(feedPath, good)

	part := h.files["v5.0.0/app"]
	bad := append([]byte{}, part...)
	bad[len(bad)-1] ^= 1
	h.put("v5.0.0/app", bad)
	try("tampered part")
	h.put("v5.0.0/app", part)

	m, sig := h.files["v5.0.0/manifest.json"], h.files["v5.0.0/manifest.json.sig"]
	h.put("v5.0.0/manifest.json", h.files["v4.0.0/manifest.json"])
	h.put("v5.0.0/manifest.json.sig", h.files["v4.0.0/manifest.json.sig"])
	try("substituted manifest")
	h.put("v5.0.0/manifest.json", m)
	h.put("v5.0.0/manifest.json.sig", sig)

	h.put(feedPath, old)
	try("replayed feed")
	h.put(feedPath, good)
	check(t, h, home, "auto")
}

func TestUpdateUndo(t *testing.T) {
	h, home, cur := setup(t, "4.0.0")
	z := archive(t, map[string][]byte{"model2": []byte("new")})
	h.put("v5.0.0/models2", z)
	h.manifest("5.0.0", func(m *Manifest) { m.Components[2] = component("models", "m2", z, "models2") })
	check(t, h, home, "auto")
	model := filepath.Join(home, "models", "model2")
	if exists(model) {
		t.Error("models changed while running")
	}
	settings := filepath.Join(outputDir(home), "settings", "runtime.json")
	extra := filepath.Join(outputDir(home), "projects", "p", "new.json")
	damage := func() { put(t, settings, `{"broken":true}`); put(t, extra, `{}`) }
	restored := func() {
		t.Helper()
		if now, _ := ready(home); now != cur || content(settings) != `{"a":1}` || exists(extra) {
			t.Fatal("not restored", now, content(settings))
		}
	}

	if j, _ := nextUpdate(home, "", cur); j == nil || !exists(model) {
		t.Fatal("not applied")
	}
	damage()
	// A power cut: the first one is retried.
	if j, err := recoverUpdate(home, "", ""); j != nil || err != nil {
		t.Fatal(err)
	}
	restored()
	if j, _ := nextUpdate(home, "", cur); j == nil {
		t.Fatal("not retried")
	}
	damage()
	recoverUpdate(home, "", "")
	restored()
	if s := loadUpdates(home); s.Skipped != "5.0.0" || s.Staged != nil {
		t.Fatalf("%+v", s)
	}
	if u := check(t, h, home, "auto"); u.status.State != "available" || !u.status.Offer.Skipped {
		t.Errorf("failed version retried: %+v", u.status)
	}
	check(t, h, home, "download")
	j, _ := nextUpdate(home, "", cur)
	damage()
	if err := undoUpdate(home, "", j, "無法啟動", false); err != nil {
		t.Fatal(err)
	}
	restored()
}

func TestRollbackRestoresSchema(t *testing.T) {
	h, home, _ := setup(t, "4.0.0")
	h.manifest("5.0.0", func(m *Manifest) { m.DataSchema = 2 })
	check(t, h, home, "auto")
	upgrade(t, home)
	settings := filepath.Join(outputDir(home), "settings", "runtime.json")
	put(t, settings, `{"v2":1}`)
	if u := check(t, h, home, "auto"); !u.status.RestoresOld || !u.status.CanRollback {
		t.Errorf("%+v", u.status)
	}
	writeJSON(stateFile(home, "update-request.json"), updateCommand{Action: "rollback"})
	upgrade(t, home)
	if content(settings) != `{"a":1}` {
		t.Error("backup not restored")
	}
}

func TestLauncherUpdate(t *testing.T) {
	saved := probeLauncher
	probeLauncher = func(string, string) error { return nil }
	defer func() { probeLauncher = saved }()
	body := []byte("new launcher")
	sum := sha256.Sum256(body)
	offer := func(min string) func(*Manifest) {
		return func(m *Manifest) {
			m.MinLauncher = min
			m.Launchers = map[string]LauncherFile{platformName(): {"99.0.0", "launcher", hex.EncodeToString(sum[:]), int64(len(body))}}
		}
	}
	h, home, cur := setup(t, "4.0.0")
	exe := filepath.Join(home, "exe")
	put(t, exe, "old launcher")
	h.put("v5.0.0/launcher", body)
	h.manifest("5.0.0", offer(""))
	check(t, h, home, "auto")
	j, err := nextUpdate(home, exe, cur)
	if err != nil || j == nil || j.Handoff == "" || content(exe) != "new launcher" {
		t.Fatal("launcher not replaced", err)
	}
	next, err := recoverUpdate(home, exe, j.Handoff)
	if err != nil || next == nil {
		t.Fatal("handoff lost", err)
	}
	if err := undoUpdate(home, exe, next, "無法啟動", false); err != nil || content(exe) != "old launcher" {
		t.Fatal("launcher not restored", err)
	}

	h.put("v6.0.0/launcher", body)
	h.manifest("6.0.0", offer("99.0.0"))
	check(t, h, home, "auto")
	j, err = nextUpdate(home, exe, cur)
	if err != nil || j == nil || j.Kind != "launcher" || loadUpdates(home).Wanted != "6.0.0" {
		t.Fatal("required launcher not installed first", err)
	}
}

func TestFeedEndpoint(t *testing.T) {
	h := newHost(t)
	remote, _ := newSource("https://github.com/o/r/releases/download/v4.0.0", base64.StdEncoding.EncodeToString(make([]byte, 32)))
	root := remote.parent()
	if root == nil || root.release("5.0.0").base.String() != "https://github.com/o/r/releases/download/v5.0.0/" {
		t.Fatal("feed root")
	}
	if flat, _ := newSource("http://127.0.0.1:9", ""); flat.parent() != nil {
		t.Error("flat source has no feed")
	}
	for _, c := range [][3]string{
		{"", "", "built"},
		{"off", "", ""},
		{"https://r.example/errors", "", "https://r.example/errors"},
		{"http://r.example/errors", "", "built"},
		{"http://127.0.0.1:9/errors", "", "built"},
		{"https://r.example/errors", "http://127.0.0.1:1/errors", "built"},
	} {
		if got := feedEndpoint(&Feed{ReportURL: c[0]}, root, "built", c[1]); got != c[2] {
			t.Errorf("%v: %q", c, got)
		}
	}
	if feedEndpoint(&Feed{ReportURL: "http://127.0.0.1:9/errors"}, h.src, "", "") == "" {
		t.Error("local test collector refused")
	}
}

func TestHealth(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"status":"ok","version":"5.0.0","ffmpeg":true}`)
	}))
	defer srv.Close()
	if err := checkHealth(srv.URL, "5.0.0"); err != nil {
		t.Error(err)
	}
	if checkHealth(srv.URL, "6.0.0") == nil || checkHealth("http://example.com", "5.0.0") == nil {
		t.Error("accepted bad health")
	}
}
