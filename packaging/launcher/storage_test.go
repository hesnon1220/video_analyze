package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func put(t *testing.T, p, body string) {
	t.Helper()
	os.MkdirAll(filepath.Dir(p), 0o755)
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func content(p string) string {
	b, _ := os.ReadFile(p)
	return string(b)
}

func TestChooseStorage(t *testing.T) {
	base := realPath(t.TempDir())
	home := filepath.Join(base, "app")
	put(t, filepath.Join(home, "userdata", "x"), "1")
	busy := filepath.Join(base, "busy")
	put(t, filepath.Join(busy, "photo.jpg"), "1")
	other := filepath.Join(base, "other")
	put(t, filepath.Join(other, storageMarker), "1")
	put(t, filepath.Join(other, "userdata", "x"), "1")

	for picked, want := range map[string]string{
		filepath.Join(base, "new dir"): filepath.Join(base, "new dir"),
		busy:                           filepath.Join(busy, storageName),
		home:                           home,
	} {
		if got, err := chooseStorage(home, picked); err != nil || got != want {
			t.Errorf("%s: got %s %v", picked, got, err)
		}
	}
	for _, bad := range []string{"", "relative", filepath.Join(home, "userdata", "sub"), filepath.Join(busy, "photo.jpg"), other} {
		if got, err := chooseStorage(home, bad); err == nil {
			t.Errorf("accepted %q as %s", bad, got)
		}
	}
	// A fresh launcher may adopt an existing storage folder.
	fresh := filepath.Join(base, "fresh")
	os.Mkdir(fresh, 0o755)
	if got, err := chooseStorage(fresh, other); err != nil || got != other {
		t.Errorf("adopt: %s %v", got, err)
	}
}

func TestMoveStorage(t *testing.T) {
	original := renameDir
	defer func() { renameDir = original }()
	for _, copying := range []bool{false, true} {
		renameDir = original
		if copying {
			renameDir = func(string, string) error { return errors.New("cross device") }
		}
		base := realPath(t.TempDir())
		home, target := filepath.Join(base, "home"), filepath.Join(base, "存放 位置")
		put(t, filepath.Join(home, "components", "app", "1", "boot.py"), "boot")
		put(t, filepath.Join(home, "userdata", "output", "a.json"), "data")
		put(t, filepath.Join(home, "state", "keep"), "state")
		if runtime.GOOS != "windows" {
			os.Symlink("boot.py", filepath.Join(home, "components", "app", "1", "link"))
		}
		ctx := context.Background()
		if err := setStorage(ctx, home, target, &UI{}); err != nil {
			t.Fatal(err)
		}
		if location(home, "userdata") != filepath.Join(target, "userdata") || exists(filepath.Join(home, "userdata")) {
			t.Fatal("not moved")
		}
		if content(filepath.Join(target, "userdata", "output", "a.json")) != "data" || !exists(filepath.Join(home, "state", "keep")) {
			t.Fatal("content lost")
		}
		if runtime.GOOS != "windows" && content(filepath.Join(target, "components", "app", "1", "link")) != "boot" {
			t.Fatal("link lost")
		}
		if copying {
			cancelled, cancel := context.WithCancel(ctx)
			cancel()
			if setStorage(cancelled, home, filepath.Join(base, "third"), &UI{}) == nil {
				t.Fatal("expected failure")
			}
			if storageRoot(home) != target || exists(filepath.Join(base, "third")) || exists(journalFile(home)) {
				t.Fatal("failed move was not undone")
			}
		}
		writeJSON(requestFile(home), storageRequest{Target: home})
		applyRequest(ctx, home, &UI{})
		if storageRoot(home) != home || exists(target) || content(filepath.Join(home, "userdata", "output", "a.json")) != "data" {
			t.Fatal("not moved back")
		}
	}
}

func TestRecoverMove(t *testing.T) {
	base := realPath(t.TempDir())
	home, target := filepath.Join(base, "home"), filepath.Join(base, "to")
	claim(home, target)
	// Interrupted before switching: one folder renamed, one half copied.
	put(t, filepath.Join(target, "components", "c"), "c")
	put(t, filepath.Join(home, "userdata", "u"), "full")
	put(t, filepath.Join(target, "userdata", "u"), "fu")
	writeJSON(journalFile(home), moveJournal{home, target})
	if err := recoverMove(home); err != nil {
		t.Fatal(err)
	}
	if content(filepath.Join(home, "components", "c")) != "c" || content(filepath.Join(home, "userdata", "u")) != "full" || exists(target) {
		t.Fatal("rollback failed")
	}
	// Interrupted after switching.
	claim(home, target)
	put(t, filepath.Join(target, "userdata", "u"), "full")
	writeJSON(journalFile(home), moveJournal{home, target})
	saveStorage(home, target)
	if err := recoverMove(home); err != nil || hasStored(home) || !exists(filepath.Join(target, "userdata", "u")) {
		t.Fatal("cleanup failed", err)
	}
}

func tarball(files map[string]string, links map[string]string) []byte {
	var b bytes.Buffer
	z := gzip.NewWriter(&b)
	w := tar.NewWriter(z)
	for name, body := range files {
		w.WriteHeader(&tar.Header{Name: name, Mode: 0o755, Size: int64(len(body)), Typeflag: tar.TypeReg})
		w.Write([]byte(body))
	}
	for name, to := range links {
		w.WriteHeader(&tar.Header{Name: name, Linkname: to, Typeflag: tar.TypeSymlink})
	}
	w.Close()
	z.Close()
	return b.Bytes()
}

func TestAssemble(t *testing.T) {
	files := map[string][]byte{
		"/py.tgz":   tarball(map[string]string{"python/bin/python3": "py", "python/lib.dll": "old"}, nil),
		"/pkg.whl":  archive(t, map[string][]byte{"pkg/__init__.py": []byte("x"), "pkg-1.data/platlib/extra": []byte("e"), "pkg-1.data/scripts/run": []byte("s"), "pkg/skip.so": []byte("s")}),
		"/over.zip": archive(t, map[string][]byte{"lib.dll": []byte("new")}),
		"/m%5B1%5D": []byte("model"),
	}
	fail := true
	hits := map[string]int{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := r.URL.EscapedPath()
		body, ok := files[key]
		if !ok || (fail && key == "/over.zip") {
			http.NotFound(w, r)
			return
		}
		if key == "/py.tgz" {
			hits[key]++
		}
		http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(body))
	}))
	defer srv.Close()
	item := func(key, format string) Download {
		sum := sha256.Sum256(files[key])
		return Download{URL: srv.URL + key, SHA256: hex.EncodeToString(sum[:]), Size: int64(len(files[key])), Format: format}
	}
	build := func(name string, ds ...Download) Component {
		c := Component{Name: name, ID: "1", Platform: platformName(), InstalledSize: 1000, SHA256: strings.Repeat("a", 64), Downloads: ds}
		for _, d := range ds {
			c.Size += d.Size
		}
		return c
	}
	py, whl, over, model := item("/py.tgz", "targz"), item("/pkg.whl", "wheel"), item("/over.zip", "zip"), item("/m%5B1%5D", "file")
	py.Strip, whl.Exclude, over.URL, model.Dest = 1, []string{"pkg/skip"}, "over.zip", "sub/model.bin"
	list := []Component{build(runtimeCPU, py, whl, over), build("models", model)}
	if err := (&Manifest{Components: list}).validate(); err != nil {
		t.Fatal(err)
	}
	src, _ := newSource(srv.URL, "")
	base := realPath(t.TempDir())
	home, root := filepath.Join(base, "home"), filepath.Join(base, "store")
	os.Mkdir(home, 0o755)
	ctx := context.Background()
	if err := setStorage(ctx, home, root, &UI{}); err != nil {
		t.Fatal(err)
	}
	models := location(home, "models")
	if install(ctx, src, home, models, list, &UI{}) == nil {
		t.Fatal("expected failure")
	}
	fail = false
	if err := install(ctx, src, home, models, list, &UI{}); err != nil {
		t.Fatal(err)
	}
	if hits["/py.tgz"] != 1 {
		t.Error("finished download was fetched again")
	}
	rt := filepath.Join(root, "components", "runtime", "1")
	site := filepath.Join(rt, filepath.FromSlash(sitePackages()))
	if content(filepath.Join(rt, "lib.dll")) != "new" || content(filepath.Join(site, "pkg", "__init__.py")) != "x" ||
		content(filepath.Join(site, "extra")) != "e" || exists(filepath.Join(site, "pkg", "skip.so")) ||
		content(filepath.Join(models, "sub", "model.bin")) != "model" || exists(filepath.Join(rt, ".assembly")) {
		t.Error("unexpected layout")
	}
	if exists(filepath.Join(home, "components")) || exists(filepath.Join(root, "updates")) {
		t.Error("leftovers")
	}

	files["/m%5B1%5D"] = []byte("MODEL")
	if src.fetchVerified(ctx, model, filepath.Join(base, "f"), func(int64) {}) == nil {
		t.Error("accepted tampered download")
	}
	for _, bad := range []Download{{URL: "http://example.com/x"}, {URL: "../x"}, {URL: "https://example.com/x", Dest: "../x"}, {URL: "file:///etc/passwd"}} {
		d := model
		d.URL = bad.URL
		if bad.Dest != "" {
			d.Dest = bad.Dest
		}
		if d.valid() {
			t.Errorf("accepted %+v", d)
		}
	}
	a := &assembler{ctx: ctx, root: base, left: 100}
	evil := tarball(map[string]string{"top/../../evil": "x"}, nil)
	put(t, filepath.Join(base, "evil.tgz"), string(evil))
	if a.add(Download{Format: "targz", Strip: 1}, filepath.Join(base, "evil.tgz"), "") == nil {
		t.Error("accepted escaping tar entry")
	}
}
