package main

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func good() Hardware {
	d := DiskInfo{Total: 1000 * gib, Free: 300 * gib, Filesystem: "NTFS", Kind: "ssd", Writable: true}
	return Hardware{
		OS:     OSInfo{Family: "windows", Build: 22631, Arch: "amd64"},
		CPU:    CPUInfo{Physical: 8, Logical: 16, Usable: 16, AVX2: true},
		Memory: MemInfo{Total: 32 * gib, Available: 20 * gib},
		GPUs:   []GPU{{Vendor: "nvidia", Name: "RTX", Total: 8 * gib, Free: 6 * gib, Driver: "591.74", Compute: "8.6"}},
		Disk:   d, DataDisk: d,
	}
}

func TestAssess(t *testing.T) {
	cases := []struct {
		name, level, rt string
		gpu             bool
		change          func(*Hardware)
	}{
		{"good", levelOK, runtimeCUDA, true, func(*Hardware) {}},
		{"no gpu", levelWarn, runtimeCPU, false, func(h *Hardware) { h.GPUs = nil }},
		{"amd", levelWarn, runtimeCPU, false, func(h *Hardware) { h.GPUs = []GPU{{Vendor: "amd", Total: 16 * gib}} }},
		{"old driver", levelWarn, runtimeCPU, false, func(h *Hardware) { h.GPUs[0].Driver = "472.12" }},
		{"old card", levelWarn, runtimeCPU, false, func(h *Hardware) { h.GPUs[0].Compute = "6.1" }},
		{"small card", levelWarn, runtimeCPU, false, func(h *Hardware) { h.GPUs[0].Total = 4 * gib }},
		{"busy card", levelWarn, runtimeCUDA, false, func(h *Hardware) { h.GPUs[0].Free = gib / 2 }},
		{"8gb", levelWarn, runtimeCUDA, true, func(h *Hardware) { h.Memory = MemInfo{7*gib + gib/2, 4 * gib} }},
		{"4gb", levelBlock, runtimeCUDA, true, func(h *Hardware) { h.Memory = MemInfo{4 * gib, 2 * gib} }},
		{"old windows", levelBlock, runtimeCUDA, true, func(h *Hardware) { h.OS.Build = 17763 }},
		{"old glibc", levelBlock, runtimeCUDA, true, func(h *Hardware) { h.OS = OSInfo{Family: "linux", Glibc: "2.31", Arch: "amd64"} }},
		{"glibc 2.4", levelBlock, runtimeCUDA, true, func(h *Hardware) { h.OS = OSInfo{Family: "linux", Glibc: "2.4", Arch: "amd64"} }},
		{"readonly", levelBlock, runtimeCUDA, true, func(h *Hardware) { h.Disk.Writable = false }},
		{"low disk", levelWarn, runtimeCUDA, true, func(h *Hardware) { h.DataDisk.Free = 20 * gib }},
		{"battery", levelWarn, runtimeCUDA, true, func(h *Hardware) { h.OnBattery = true }},
	}
	for _, c := range cases {
		h := good()
		c.change(&h)
		a := assess(h, 0)
		if a.Level != c.level || a.Runtime != c.rt || a.GPUUsable != c.gpu {
			t.Errorf("%s: got %+v", c.name, a)
		}
	}
	if a := assess(good(), 400*gib); a.Level != levelBlock {
		t.Error("install without space must block")
	}
	if !isSynced(`C:\Users\x\OneDrive - Corp\AutoAMV`) || isSynced(`D:\AutoAMV`) {
		t.Error("sync detection")
	}
}

func TestDetect(t *testing.T) {
	dir := t.TempDir()
	hw := detect(dir, filepath.Join(dir, "userdata"))
	if hw.CPU.Logical == 0 || hw.Memory.Total == 0 || !hw.Disk.Writable || hw.Disk.Total == 0 {
		t.Fatalf("%+v", hw)
	}
	if entries, _ := os.ReadDir(dir); len(entries) != 0 {
		t.Fatal("detection left files behind")
	}
}

func archive(t *testing.T, files map[string][]byte) []byte {
	var b bytes.Buffer
	z := zip.NewWriter(&b)
	for name, body := range files {
		h := &zip.FileHeader{Name: name, Method: zip.Store}
		h.SetMode(0o755)
		w, _ := z.CreateHeader(h)
		w.Write(body)
	}
	z.Close()
	return b.Bytes()
}

func component(name, id string, body []byte, parts ...string) Component {
	sum := sha256.Sum256(body)
	return Component{Name: name, ID: id, Platform: platformName(), Size: int64(len(body)), InstalledSize: int64(len(body)),
		SHA256: hex.EncodeToString(sum[:]), Parts: parts}
}

func TestInstallResumes(t *testing.T) {
	big := make([]byte, 3<<20)
	rand.Read(big)
	files := map[string][]byte{}
	m := Manifest{Version: "4.0.0"}
	for _, name := range []string{"app", "tools", "models"} {
		files[name] = archive(t, map[string][]byte{"dir/file": []byte(name)})
		m.Components = append(m.Components, component(name, "1.0", files[name], name))
	}
	rt := archive(t, map[string][]byte{"bin/python3": big})
	files["rt.0"], files["rt.1"] = rt[:2<<20], rt[2<<20:]
	m.Components = append(m.Components, component(runtimeCPU, "cpu-1", rt, "rt.0", "rt.1"))
	files["manifest.json"], _ = json.Marshal(m)

	pub, priv, _ := ed25519.GenerateKey(nil)
	files["manifest.json.sig"] = []byte(base64.StdEncoding.EncodeToString(ed25519.Sign(priv, files["manifest.json"])))

	var cut, resumed atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		name := strings.TrimPrefix(r.URL.Path, "/")
		body := files[name]
		if name == "rt.0" && cut.CompareAndSwap(false, true) {
			w.Header().Set("Content-Length", strconv.Itoa(len(body)))
			w.Write(body[:3<<19])
			return
		}
		if r.Header.Get("Range") != "" {
			resumed.Store(true)
		}
		http.ServeContent(w, r, name, time.Time{}, bytes.NewReader(body))
	}))
	defer srv.Close()

	ctx := context.Background()
	src, err := newSource(srv.URL, base64.StdEncoding.EncodeToString(pub))
	if err != nil {
		t.Fatal(err)
	}
	src.retry = time.Millisecond
	got, err := src.manifest(ctx)
	if err != nil {
		t.Fatal(err)
	}
	list, kind, err := got.choose(runtimeCUDA)
	if err != nil || kind != runtimeCPU {
		t.Fatal("expected fallback to the CPU runtime", err)
	}
	home := t.TempDir()
	models := filepath.Join(home, "models")
	os.MkdirAll(models, 0o755)
	os.WriteFile(filepath.Join(models, "mine"), nil, 0o644)
	if err := install(ctx, src, home, models, list, &UI{}); err != nil {
		t.Fatal(err)
	}
	if !resumed.Load() {
		t.Error("download did not resume")
	}
	if cur, ok := ready(home); !ok || cur.Runtime != "cpu-1" {
		t.Error("state not written")
	}
	if b, _ := os.ReadFile(filepath.Join(home, "components/runtime/cpu-1/bin/python3")); !bytes.Equal(b, big) {
		t.Error("content differs")
	}
	if _, err := os.Stat(filepath.Join(models, "mine")); err != nil {
		t.Error("existing model removed")
	}

	other, _, _ := ed25519.GenerateKey(nil)
	bad, _ := newSource(srv.URL, base64.StdEncoding.EncodeToString(other))
	if _, err := bad.manifest(ctx); err == nil {
		t.Error("accepted a foreign signature")
	}

	files["app"] = archive(t, map[string][]byte{"dir/file": []byte("bad")})
	if _, err := src.download(ctx, m.Components[0], filepath.Join(home, "x"), func(int64) {}); err == nil {
		t.Error("accepted tampered content")
	}
}

func TestSourceRules(t *testing.T) {
	for _, u := range []string{"http://example.com/", "https://example.com/", "file:///x", "https://a:b@example.com"} {
		if _, err := newSource(u, ""); err == nil {
			t.Error("accepted", u)
		}
	}
	m := Manifest{Components: []Component{component("app", "1", []byte("x"), "../secret")}}
	if m.validate() == nil {
		t.Error("accepted escaping part")
	}
}

func TestUnpackLimits(t *testing.T) {
	try := func(body []byte, limit int64) error {
		return unpack(context.Background(), bytes.NewReader(body), int64(len(body)), filepath.Join(t.TempDir(), "r"), limit)
	}
	for _, name := range []string{"../evil", "/evil", "a/../../evil", `a\..\evil`} {
		if try(archive(t, map[string][]byte{name: nil}), 100) == nil {
			t.Error("accepted", name)
		}
	}
	if try(archive(t, map[string][]byte{"a": make([]byte, 200)}), 100) == nil {
		t.Error("accepted oversized content")
	}
	if runtime.GOOS == "windows" {
		return
	}
	linked := func(to string) []byte {
		var b bytes.Buffer
		z := zip.NewWriter(&b)
		w, _ := z.Create("lib/real")
		fmt.Fprint(w, "x")
		h := &zip.FileHeader{Name: "lib/link"}
		h.SetMode(os.ModeSymlink | 0o777)
		w, _ = z.CreateHeader(h)
		fmt.Fprint(w, to)
		z.Close()
		return b.Bytes()
	}
	if err := try(linked("real"), 100); err != nil {
		t.Error(err)
	}
	if try(linked("../../outside"), 100) == nil || try(linked("/etc/passwd"), 100) == nil {
		t.Error("accepted escaping link")
	}
}
