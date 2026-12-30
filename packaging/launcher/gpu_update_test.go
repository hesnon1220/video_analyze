package main

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

func withDriver(driver string) []GPU {
	g := good().GPUs
	g[0].Driver = driver
	return g
}

func TestDriverRequirement(t *testing.T) {
	for driver, usable := range map[string]bool{
		"550.54.14": false, "566.36": false, "575.57.08": false, "579.99": false,
		"580": true, "580.65.06": true, "580.88": true, "591.74": true, "600.10": true,
	} {
		hw := good()
		hw.GPUs = withDriver(driver)
		a := assess(hw, 0)
		if (a.Runtime == runtimeCUDA) != usable || a.GPUUsable != usable {
			t.Errorf("%s: %+v", driver, a)
		}
		if !usable && !strings.Contains(gpuProblem(hw), "580") {
			t.Errorf("%s: %q", driver, gpuProblem(hw))
		}
	}
	hw := good()
	hw.GPUs = withDriver("566.36")
	if !assessInstalled(hw, Current{App: "4.0.0-alpha.4", Runtime: "cuda-1"}).GPUUsable {
		t.Error("a 4.x GPU runtime lost its GPU")
	}
	for _, cur := range []Current{{App: "5.0.0-alpha.1", Runtime: "cuda-2"}, {App: "5.0.0", Runtime: "cpu-2"}, {App: "3.0.0", Runtime: "cuda-proto"}} {
		if assessInstalled(hw, cur).GPUUsable {
			t.Errorf("%+v accepted an old driver", cur)
		}
	}
	hw.GPUs = withDriver("535.10")
	if assessInstalled(hw, Current{App: "4.0.0", Runtime: "cuda-1"}).GPUUsable {
		t.Error("4.x accepted a driver below its own limit")
	}
}

// addComponent publishes one more component for release v.
func (h *host) addComponent(m *Manifest, name, id string, files map[string]string) Component {
	body := map[string][]byte{}
	for k, v := range files {
		body[k] = []byte(v)
	}
	z := archive(h.t, body)
	part := name + "-" + id
	h.put("v"+m.Version+"/"+part, z)
	c := component(name, id, z, part)
	if strings.HasPrefix(name, "models") {
		c.Platform = "any"
	}
	m.Components = append(m.Components, c)
	return c
}

func drop(m *Manifest, name string) {
	var kept []Component
	for _, c := range m.Components {
		if c.Name != name {
			kept = append(kept, c)
		}
	}
	m.Components = kept
}

// v5 turns a test manifest into one with per-runtime models.
func (h *host) v5(m *Manifest) {
	m.MinLauncher = "1.5.0"
	drop(m, "models")
	drop(m, runtimeCPU)
	h.addComponent(m, runtimeCPU, "cpu-2", map[string]string{"bin/python3": "py2"})
	h.addComponent(m, runtimeCUDA, "cuda-2", map[string]string{"bin/python3": "py13"})
	h.addComponent(m, "models-cpu", "cpu-m2", map[string]string{"model": "model", "beat.onnx": "onnx", "auto_lyrics/whisper/model.bin": "w2"})
	h.addComponent(m, "models-cuda", "cuda-m2", map[string]string{"model": "model", "beat.safetensors": "st", "auto_lyrics/whisper/model.bin": "w2"})
}

func setupCUDA(t *testing.T) (*host, string, Current) {
	h := newHost(t)
	home := t.TempDir()
	m := h.manifest("4.0.0", func(m *Manifest) {
		m.MinLauncher = "1.4.0"
		h.addComponent(m, runtimeCUDA, "cuda-1", map[string]string{"bin/python3": "py12"})
	})
	list, kind, err := m.choose(runtimeCUDA)
	if err != nil || kind != runtimeCUDA {
		t.Fatal(kind, err)
	}
	if err := install(context.Background(), h.src.release("4.0.0"), home, location(home, "models"), list, &UI{}); err != nil {
		t.Fatal(err)
	}
	cur := currentOf(list)
	recordInstall(home, &m, cur)
	put(t, filepath.Join(outputDir(home), "settings", "runtime.json"), `{"a":1}`)
	return h, home, cur
}

func checkWith(t *testing.T, h *host, home, action string, gpus []GPU) (*Updater, []string) {
	t.Helper()
	cur, _ := ready(home)
	u := newUpdater(home, h.src, cur)
	var log []string
	u.gpus = func() []GPU { return gpus }
	u.onLog = func(s string) { log = append(log, s) }
	u.sync(loadUpdates(home))
	if err := u.handle(context.Background(), updateCommand{Action: action}); err != nil {
		t.Fatal(err)
	}
	return u, log
}

func TestChooseModels(t *testing.T) {
	c := func(name, id, platform string) Component {
		comp := component(name, id, []byte(id), name)
		comp.Platform = platform
		return comp
	}
	p := platformName()
	base := []Component{c("app", "5.0.0", p), c("tools", "t", p), c(runtimeCPU, "cpu-1", p)}
	cuda := c(runtimeCUDA, "cuda-1", p)
	mcpu, mcuda, shared := c("models-cpu", "cpu-m", "any"), c("models-cuda", "cuda-m", "any"), c("models", "base-m", "any")
	for _, tc := range []struct {
		name  string
		extra []Component
		want  string
		kind  string
		id    string
	}{
		{"cpu", []Component{cuda, mcuda, mcpu}, runtimeCPU, runtimeCPU, "cpu-m"},
		{"cuda", []Component{cuda, mcpu, mcuda}, runtimeCUDA, runtimeCUDA, "cuda-m"},
		{"no cuda runtime", []Component{mcuda, mcpu}, runtimeCUDA, runtimeCPU, "cpu-m"},
		{"legacy cpu", []Component{cuda, shared}, runtimeCPU, runtimeCPU, "base-m"},
		{"legacy cuda", []Component{cuda, shared}, runtimeCUDA, runtimeCUDA, "base-m"},
		{"specific wins", []Component{cuda, shared, mcuda}, runtimeCUDA, runtimeCUDA, "cuda-m"},
		{"fallback", []Component{cuda, shared, mcuda}, runtimeCPU, runtimeCPU, "base-m"},
		{"per platform", []Component{c("models-cpu", "cpu-p", p)}, runtimeCPU, runtimeCPU, "cpu-p"},
		{"other kind only", []Component{cuda, mcuda}, runtimeCPU, "", ""},
	} {
		m := Manifest{Components: append(append([]Component{}, base...), tc.extra...)}
		if err := m.validate(); err != nil {
			t.Fatal(err)
		}
		list, kind, err := m.choose(tc.want)
		if tc.id == "" {
			if err == nil {
				t.Errorf("%s: accepted", tc.name)
			}
			continue
		}
		if err != nil || kind != tc.kind {
			t.Errorf("%s: %s %v", tc.name, kind, err)
			continue
		}
		got := list[len(list)-1]
		if got.Name != "models" || got.ID != tc.id || componentDir("r", "M", got) != "M" {
			t.Errorf("%s: %+v", tc.name, got)
		}
		for i, e := range tc.extra {
			if m.Components[len(base)+i].Name != e.Name {
				t.Errorf("%s: manifest changed", tc.name)
			}
		}
	}
}

func TestModelsPerRuntimeFlow(t *testing.T) {
	h, home, old := setupCUDA(t)
	models := location(home, "models")
	onDemand := filepath.Join(models, "auto_lyrics", "siglip2", "vision.safetensors")
	put(t, onDemand, "downloaded")
	put(t, filepath.Join(models, "auto_lyrics", "whisper", "model.bin"), "w1")
	put(t, filepath.Join(models, "auto_lyrics", "whisper", "extra"), "mine")
	kept := func(when string) {
		t.Helper()
		if content(onDemand) != "downloaded" || content(filepath.Join(models, "auto_lyrics", "whisper", "extra")) != "mine" {
			t.Errorf("on-demand models lost after %s", when)
		}
	}

	m := h.manifest("5.0.0", h.v5)
	want, _ := m.find("models-cuda")
	u, log := checkWith(t, h, home, "auto", good().GPUs)
	st := loadUpdates(home).Staged
	if st == nil || st.Runtime != "cuda-2" || st.Models != want.SHA256 || st.Fallback != "" || len(log) != 0 {
		t.Fatalf("%+v %v", st, log)
	}
	if u.status.Offer.Notes != "notes 5.0.0" || !installed(stagedModels(home), want) {
		t.Errorf("%+v", u.status.Offer)
	}
	if h.hits["v5.0.0/models-cpu-cpu-m2"] != 0 {
		t.Error("downloaded the other model set")
	}
	cleanUpdates(home, false)
	if !installed(stagedModels(home), want) {
		t.Fatal("cleanup removed staged models")
	}
	if cur := upgrade(t, home); cur.Runtime != "cuda-2" {
		t.Fatal(cur)
	}
	if !installed(models, want) || content(filepath.Join(models, "auto_lyrics", "whisper", "model.bin")) != "w2" {
		t.Error("models not applied")
	}
	if n := loadUpdates(home).Notice; n.Text != "已更新到 5.0.0。" {
		t.Error(n.Text)
	}
	kept("update")
	cleanUpdates(home, false)
	if exists(filepath.Join(home, "updates")) || exists(filepath.Join(home, "components", "models-cuda")) {
		t.Error("leftovers")
	}
	writeJSON(stateFile(home, "update-request.json"), updateCommand{Action: "rollback"})
	if cur := upgrade(t, home); cur != old {
		t.Fatal("rollback", cur)
	}
	cleanUpdates(home, false)
	kept("rollback")
	if content(filepath.Join(models, "model")) != "model" {
		t.Error("shared model lost")
	}

	// A fresh installation into an existing folder keeps them as well.
	list, _, _ := m.choose(runtimeCPU)
	if err := install(context.Background(), h.src.release("5.0.0"), home, models, list, &UI{}); err != nil {
		t.Fatal(err)
	}
	kept("install")
	if !installed(models, list[3]) || !exists(filepath.Join(models, "beat.onnx")) {
		t.Error("cpu models not installed")
	}
}

func TestUpdateFallsBackToCPU(t *testing.T) {
	h, home, old := setupCUDA(t)
	m := h.manifest("5.0.0", h.v5)
	gpus := withDriver("566.36")
	put(t, stateFile(home, "update-settings.json"), `{"mode":"notify"}`)

	u, log := checkWith(t, h, home, "auto", gpus)
	if u.status.State != "available" || !strings.Contains(u.status.Offer.Notes, "566.36") || !strings.Contains(u.status.Offer.Notes, "notes 5.0.0") {
		t.Fatalf("%+v", u.status.Offer)
	}
	if len(log) != 1 || !strings.Contains(log[0], "580") {
		t.Errorf("log: %v", log)
	}
	u.handle(context.Background(), updateCommand{Action: "check"})
	if len(log) != 1 {
		t.Errorf("logged twice: %v", log)
	}

	u, _ = checkWith(t, h, home, "download", gpus)
	want, _ := m.find("models-cpu")
	st := loadUpdates(home).Staged
	if st == nil || st.Runtime != "cpu-2" || st.Models != want.SHA256 || st.Notes != "notes 5.0.0" {
		t.Fatalf("%+v", st)
	}
	if h.hits["v5.0.0/runtime-cuda-cuda-2"] != 0 {
		t.Error("downloaded the GPU runtime")
	}
	var shown UpdateStatus
	readJSON(stateFile(home, "update-status.json"), &shown)
	if shown.State != "ready" || !strings.Contains(shown.Offer.Notes, "CPU 版") {
		t.Errorf("%+v", shown)
	}

	// An interrupted attempt keeps the reason.
	if j, _ := nextUpdate(home, "", old); j == nil {
		t.Fatal("not applied")
	}
	if _, err := recoverUpdate(home, "", ""); err != nil {
		t.Fatal(err)
	}
	if cur := upgrade(t, home); cur.Runtime != "cpu-2" {
		t.Fatal(cur)
	}
	u, _ = checkWith(t, h, home, "auto", gpus)
	n := u.status.Notice
	if n == nil || n.Kind != "updated" || !strings.Contains(n.Text, "566.36") || !strings.Contains(n.Text, "已改裝 CPU 版") {
		t.Errorf("%+v", n)
	}
	cleanUpdates(home, false)
	if !u.status.CanRollback {
		t.Fatal("cannot roll back")
	}
	writeJSON(stateFile(home, "update-request.json"), updateCommand{Action: "rollback"})
	if cur := upgrade(t, home); cur != old {
		t.Fatal("rollback", cur)
	}
	hw := good()
	hw.GPUs = gpus
	if !assessInstalled(hw, old).GPUUsable {
		t.Error("rolled back release lost its GPU")
	}
	// With a newer driver the same update takes the GPU runtime.
	checkWith(t, h, home, "download", withDriver("580.88"))
	if st := loadUpdates(home).Staged; st == nil || st.Runtime != "cuda-2" || st.Fallback != "" {
		t.Errorf("%+v", st)
	}
}

func TestRuntimeFor(t *testing.T) {
	both := &Manifest{Components: []Component{
		component(runtimeCPU, "cpu-2", []byte("a"), "a"), component(runtimeCUDA, "cuda-2", []byte("b"), "b")}}
	only := &Manifest{Components: both.Components[1:]}
	mod := func(f func(*GPU)) []GPU {
		g := good().GPUs
		f(&g[0])
		return g
	}
	for _, tc := range []struct {
		name, cur string
		m         *Manifest
		gpus      []GPU
		want      string
		why       bool
	}{
		{"fine", "cuda-1", both, good().GPUs, runtimeCUDA, false},
		{"busy", "cuda-1", both, mod(func(g *GPU) { g.Free = 0 }), runtimeCUDA, false},
		{"driver", "cuda-1", both, withDriver("570.1"), runtimeCPU, true},
		{"no driver", "cuda-1", both, withDriver(""), runtimeCPU, true},
		{"compute", "cuda-1", both, mod(func(g *GPU) { g.Compute = "7.0" }), runtimeCPU, true},
		{"memory", "cuda-1", both, mod(func(g *GPU) { g.Total = 4 * gib }), runtimeCPU, true},
		{"gone", "cuda-1", both, nil, runtimeCPU, true},
		{"same runtime", "cuda-2", both, withDriver("570.1"), runtimeCUDA, false},
		{"no cpu runtime", "cuda-1", only, withDriver("570.1"), runtimeCUDA, false},
		{"cpu stays", "cpu-1", both, good().GPUs, runtimeCPU, false},
	} {
		u := &Updater{cur: Current{Runtime: tc.cur}, gpus: func() []GPU { return tc.gpus }}
		got, why := u.runtimeFor(tc.m)
		if got != tc.want || (why != "") != tc.why {
			t.Errorf("%s: %s %q", tc.name, got, why)
		}
	}
	calls := 0
	u := &Updater{cur: Current{Runtime: "cuda-1"}, gpus: func() []GPU {
		if calls++; calls == 1 {
			return withDriver("")
		}
		return good().GPUs
	}}
	if got, _ := u.runtimeFor(both); got != runtimeCUDA {
		t.Error("a passing detection failure dropped the GPU runtime")
	}
	if st := (&Staged{Fallback: "x"}); st.offerNotes() != st.fallbackBefore() {
		t.Error(st.offerNotes())
	}
}

func TestSessionLog(t *testing.T) {
	s := &session{}
	s.logf("one")
	var b bytes.Buffer
	s.attachLog(&b)
	s.logf("%d", 2)
	s.attachLog(nil)
	if b.String() != "one\n2\n" {
		t.Errorf("%q", b.String())
	}
}

func TestLauncherHandoffTo150(t *testing.T) {
	if !versionAtLeast(version, "1.5.0") {
		t.Fatal("launcher is", version)
	}
	savedVersion, savedProbe := version, probeLauncher
	probeLauncher = func(string, string) error { return nil }
	defer func() { version, probeLauncher = savedVersion, savedProbe }()

	h, home, cur := setupCUDA(t)
	exe := filepath.Join(home, "exe")
	put(t, exe, "old launcher")
	body := []byte("launcher 1.5.0")
	sum := sha256.Sum256(body)
	h.put("v5.0.0/launcher", body)
	h.manifest("5.0.0", func(m *Manifest) {
		h.v5(m)
		m.Launchers = map[string]LauncherFile{platformName(): {"1.5.0", "launcher", hex.EncodeToString(sum[:]), int64(len(body))}}
	})

	version = "1.4.0"
	checkWith(t, h, home, "auto", withDriver("566.36"))
	if st := loadUpdates(home).Staged; st == nil || !st.LauncherOnly {
		t.Fatalf("%+v", st)
	}
	if h.hits["v5.0.0/app"] != 0 || h.hits["v5.0.0/runtime-cuda-cuda-2"] != 0 {
		t.Error("the old launcher downloaded components")
	}
	j, err := nextUpdate(home, exe, cur)
	if err != nil || j == nil || j.Kind != "launcher" || content(exe) != string(body) {
		t.Fatal("launcher not replaced", err)
	}

	version = "1.5.0"
	if next, err := recoverUpdate(home, exe, j.Handoff); next != nil || err != nil {
		t.Fatal(next, err)
	}
	checkWith(t, h, home, "auto", withDriver("566.36"))
	if st := loadUpdates(home).Staged; st == nil || st.LauncherOnly || !st.Requested || st.Runtime != "cpu-2" || st.Launcher != nil {
		t.Fatalf("%+v", st)
	}
	if now := upgrade(t, home); now.App != "5.0.0" || now.Runtime != "cpu-2" {
		t.Fatal(now)
	}
}

type roundTrip func(*http.Request) (*http.Response, error)

func (f roundTrip) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

const torchWheel = "torch-2.16.0%2Bcu132-cp311-cp311-win_amd64.whl"

func TestTorchWheelURL(t *testing.T) {
	wheel := archive(t, map[string][]byte{
		"torch/__init__.py":                         []byte("x"),
		"torch-2.16.0+cu132.dist-info/METADATA":     []byte("m"),
		"torch-2.16.0+cu132.data/purelib/extra.py":  []byte("e"),
		"torch-2.16.0+cu132.data/data/share/notice": []byte("n"),
	})
	sum := sha256.Sum256(wheel)
	for _, hostName := range []string{"download.pytorch.org", "download-r2.pytorch.org"} {
		d := Download{URL: "https://" + hostName + "/whl/cu132/" + torchWheel, SHA256: hex.EncodeToString(sum[:]), Size: int64(len(wheel)), Format: "wheel"}
		c := Component{Name: runtimeCUDA, ID: "cuda-1", Platform: platformName(), Size: d.Size, InstalledSize: 100, SHA256: d.SHA256, Downloads: []Download{d}}
		if err := (&Manifest{Components: []Component{c}}).validate(); err != nil {
			t.Fatal(hostName, err)
		}
		if d.label() != strings.Replace(torchWheel, "%2B", "+", 1) {
			t.Error(d.label())
		}
		src, _ := newSource("http://127.0.0.1:9", "")
		var mu sync.Mutex
		var seen []string
		src.client.Transport = roundTrip(func(r *http.Request) (*http.Response, error) {
			mu.Lock()
			seen = append(seen, r.URL.String())
			mu.Unlock()
			resp := &http.Response{StatusCode: 200, Header: http.Header{}, Request: r,
				ContentLength: int64(len(wheel)), Body: io.NopCloser(bytes.NewReader(wheel))}
			if r.URL.Host == "download.pytorch.org" {
				resp.StatusCode, resp.ContentLength, resp.Body = 302, 0, http.NoBody
				resp.Header.Set("Location", "https://download-r2.pytorch.org/whl/cu132/"+torchWheel)
			}
			return resp, nil
		})
		dir := t.TempDir()
		staging := filepath.Join(dir, "s")
		if err := src.assemble(context.Background(), c, filepath.Join(dir, "c"), staging, "", func(int64) {}, &UI{}); err != nil {
			t.Fatal(err)
		}
		if seen[0] != d.URL || seen[len(seen)-1] != "https://download-r2.pytorch.org/whl/cu132/"+torchWheel {
			t.Errorf("requested %v", seen)
		}
		site := filepath.Join(staging, filepath.FromSlash(sitePackages()))
		if content(filepath.Join(site, "torch-2.16.0+cu132.dist-info", "METADATA")) != "m" ||
			content(filepath.Join(site, "extra.py")) != "e" || content(filepath.Join(staging, "share", "notice")) != "n" {
			t.Error("unexpected layout")
		}
	}
}

func TestLargeWheelSizes(t *testing.T) {
	sum := strings.Repeat("a", 64)
	d := Download{URL: "https://download-r2.pytorch.org/whl/cu132/" + torchWheel, SHA256: sum, Size: 3 * gib, Format: "wheel"}
	c := Component{Name: runtimeCUDA, ID: "cuda-1", Platform: platformName(), Size: 6 * gib, InstalledSize: 9 * gib, SHA256: sum, Downloads: []Download{d, d}}
	if err := (&Manifest{Components: []Component{c}}).validate(); err != nil {
		t.Fatal(err)
	}
	if need := spaceNeeded([]Component{c}); need != 12*gib+gib/2 {
		t.Error(need)
	}
	dir := t.TempDir()
	a := &assembler{ctx: context.Background(), root: dir, left: 5 * gib}
	if err := a.write("f", strings.NewReader("abc"), 0o644); err != nil || a.left != 5*gib-3 {
		t.Error(a.left, err)
	}
}

// sparse creates a file of the given size that takes no space.
func sparse(t *testing.T, p string, size int64) {
	t.Helper()
	if runtime.GOOS != "linux" {
		t.Skip("needs sparse files")
	}
	os.MkdirAll(filepath.Dir(p), 0o755)
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := f.Truncate(size); err != nil {
		t.Skip(err)
	}
}

func TestLargeDownloadResumes(t *testing.T) {
	const offset = int64(5*gib + 123)
	dest := filepath.Join(t.TempDir(), "0")
	sparse(t, dest+".part", offset)
	var asked string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked = r.Header.Get("Range")
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", offset, offset+3, offset+4))
		w.WriteHeader(206)
		w.Write([]byte("tail"))
	}))
	defer srv.Close()
	src, _ := newSource(srv.URL, "")
	src.retry = time.Millisecond
	var last int64
	size, err := src.fetch(context.Background(), "w", dest, offset+4, func(n int64) { last = n })
	if err != nil || size != offset+4 || last != size || asked != fmt.Sprintf("bytes=%d-", offset) {
		t.Fatal(size, last, asked, err)
	}
	f, _ := os.Open(dest)
	defer f.Close()
	j := &joined{files: []*os.File{f}, sizes: []int64{size}, total: size}
	buf := make([]byte, 4)
	if _, err := j.ReadAt(buf, offset); err != nil || string(buf) != "tail" {
		t.Errorf("%q %v", buf, err)
	}
}

func TestLargeWheelUnpacks(t *testing.T) {
	for _, offset := range []int64{5 * gib / 2, 9 * gib / 2} { // beyond 2 GiB, and zip64
		dir := t.TempDir()
		file := filepath.Join(dir, "w")
		sparse(t, file, offset)
		f, err := os.OpenFile(file, os.O_WRONLY, 0)
		if err != nil {
			t.Fatal(err)
		}
		f.Seek(offset, io.SeekStart)
		z := zip.NewWriter(f)
		z.SetOffset(offset)
		w, _ := z.Create("torch/lib/libtorch.so")
		w.Write([]byte("lib"))
		if err := z.Close(); err != nil {
			t.Fatal(err)
		}
		f.Close()

		a := &assembler{ctx: context.Background(), root: filepath.Join(dir, "r"), left: 6 * gib}
		if err := a.add(Download{Format: "wheel", Size: offset}, file, ""); err != nil {
			t.Fatal(offset, err)
		}
		if content(filepath.Join(a.root, filepath.FromSlash(sitePackages()), "torch", "lib", "libtorch.so")) != "lib" {
			t.Error("not unpacked", offset)
		}
	}
}
