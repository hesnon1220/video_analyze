package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSignAndVerify(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "keys", "a.key")
	pub, err := keygen(file)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := keygen(file); err == nil {
		t.Error("overwrote an existing key")
	}
	other, _ := keygen(filepath.Join(dir, "b.key"))
	key, err := load(file)
	if err != nil || public(key) != pub {
		t.Fatal("cannot reload key", err)
	}
	manifest := filepath.Join(dir, "manifest.json")
	os.WriteFile(manifest, []byte(`{"version":"4.0.0"}`), 0o644)
	if err := sign(key, manifest); err != nil {
		t.Fatal(err)
	}
	if err := verify(other+","+pub, manifest); err != nil {
		t.Error(err)
	}
	if verify(other, manifest) == nil || verify("", manifest) == nil {
		t.Error("accepted an untrusted signature")
	}
	os.WriteFile(manifest, []byte(`{"version":"9.0.0"}`), 0o644)
	if verify(pub, manifest) == nil {
		t.Error("accepted a changed manifest")
	}

	sealed := filepath.Join(dir, "updates.json")
	if err := seal(key, manifest, sealed); err != nil {
		t.Fatal(err)
	}
	if body, err := open(pub, sealed); err != nil || string(body) != `{"version":"9.0.0"}` {
		t.Error("cannot open envelope", err)
	}
	if _, err := open(other, sealed); err == nil {
		t.Error("opened an untrusted envelope")
	}

	os.WriteFile(filepath.Join(dir, "bad.key"), []byte(header+"\nsecretvalue"), 0o600)
	if _, err := load(filepath.Join(dir, "bad.key")); err == nil || strings.Contains(err.Error(), "secretvalue") {
		t.Error("bad key handling", err)
	}
	os.Mkdir(filepath.Join(dir, ".git"), 0o755)
	if _, err := keygen(filepath.Join(dir, "sub", "c.key")); err == nil {
		t.Error("created a key inside a repository")
	}
}
