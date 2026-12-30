package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestVCRedistParsing(t *testing.T) {
	cab := make([]byte, 64)
	copy(cab, cabMagic)
	binary.LittleEndian.PutUint32(cab[8:], 64)
	cab[24], cab[25] = 3, 1
	bogus := append([]byte{}, cab...)
	binary.LittleEndian.PutUint32(bogus[8:], 1<<30)
	data := append(append(append([]byte("MZ"), bogus...), cab...), cab...)
	if got := cabinets(data); len(got) != 2 || !bytes.Equal(got[0], cab) {
		t.Errorf("found %d cabinets", len(got))
	}

	d := Download{URL: "https://example.com/vc.exe", SHA256: strings.Repeat("a", 64), Size: 1,
		Format: "vcredist", Include: []string{"msvcp140.dll"}}
	if !d.valid() {
		t.Error("rejected valid entry")
	}
	for _, bad := range [][]string{nil, {"../x.dll"}, {"*.dll"}, {"run.exe"}} {
		d.Include = bad
		if d.valid() {
			t.Errorf("accepted %v", bad)
		}
	}
}

// AUTOAMV_TEST_VCREDIST points at a downloaded VC_redist.x64.exe.
func TestVCRedistExtract(t *testing.T) {
	src := os.Getenv("AUTOAMV_TEST_VCREDIST")
	if runtime.GOOS != "windows" || src == "" {
		t.Skip("needs Windows and AUTOAMV_TEST_VCREDIST")
	}
	base := filepath.Join(t.TempDir(), "存放 區")
	os.Mkdir(base, 0o755)
	body, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(base, "0")
	os.WriteFile(file, body, 0o644)
	a := &assembler{ctx: context.Background(), root: base, left: 10 << 20}
	names := []string{"msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll"}
	if err := a.add(Download{Format: "vcredist", Include: names, Dest: "rt"}, file, ""); err != nil {
		t.Fatal(err)
	}
	for _, n := range names {
		if !strings.HasPrefix(content(filepath.Join(base, "rt", n)), "MZ") {
			t.Errorf("missing %s", n)
		}
	}
}
