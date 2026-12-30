// Command signrelease creates the Ed25519 keys that sign release manifests.
//
//	signrelease keygen [-key FILE]          create a key and print its public half
//	signrelease pubkey [-key FILE]          print the public half
//	signrelease sign [-key FILE] FILE       write FILE.sig
//	signrelease verify -pub KEYS FILE       check FILE.sig
//	signrelease seal [-key FILE] IN OUT     write IN and its signature as one envelope
//	signrelease open -pub KEYS FILE         check an envelope and print its content
//
// The private key defaults to ~/.autoamv-signing/release.key and is never printed.
package main

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const header = "autoamv-ed25519-private-v1"

var b64 = base64.StdEncoding

func defaultKey() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, ".autoamv-signing", "release.key")
}

// inRepository reports whether dir lies inside a Git working tree.
func inRepository(dir string) bool {
	for {
		if _, err := os.Stat(filepath.Join(dir, ".git")); err == nil {
			return true
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return false
		}
		dir = parent
	}
}

func public(key ed25519.PrivateKey) string {
	return b64.EncodeToString(key.Public().(ed25519.PublicKey))
}

func keygen(file string) (string, error) {
	file, err := filepath.Abs(file)
	if err != nil {
		return "", err
	}
	if inRepository(filepath.Dir(file)) {
		return "", errors.New("keep the private key outside any Git repository")
	}
	_, key, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(file), 0o700); err != nil {
		return "", err
	}
	f, err := os.OpenFile(file, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return "", err
	}
	_, err = fmt.Fprintf(f, "%s\n%s\n", header, b64.EncodeToString(key.Seed()))
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(file)
		return "", err
	}
	return public(key), nil
}

func load(file string) (ed25519.PrivateKey, error) {
	body, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	fields := strings.Fields(string(body))
	if len(fields) != 2 || fields[0] != header {
		return nil, fmt.Errorf("%s is not a signing key", file)
	}
	seed, err := b64.DecodeString(fields[1])
	if err != nil || len(seed) != ed25519.SeedSize {
		return nil, fmt.Errorf("%s is damaged", file)
	}
	return ed25519.NewKeyFromSeed(seed), nil
}

func sign(key ed25519.PrivateKey, file string) error {
	body, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	return os.WriteFile(file+".sig", []byte(b64.EncodeToString(ed25519.Sign(key, body))+"\n"), 0o644)
}

// envelope keeps content and signature in one file so both are replaced together.
type envelope struct {
	Payload   string `json:"payload"`
	Signature string `json:"signature"`
}

func seal(key ed25519.PrivateKey, in, out string) error {
	body, err := os.ReadFile(in)
	if err != nil {
		return err
	}
	e, _ := json.Marshal(envelope{b64.EncodeToString(body), b64.EncodeToString(ed25519.Sign(key, body))})
	return os.WriteFile(out, append(e, '\n'), 0o644)
}

func open(keys, file string) ([]byte, error) {
	raw, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	var e envelope
	if err := json.Unmarshal(raw, &e); err != nil {
		return nil, errors.New("envelope is malformed")
	}
	body, err := b64.DecodeString(e.Payload)
	if err != nil {
		return nil, errors.New("envelope is malformed")
	}
	return body, check(keys, body, e.Signature)
}

func verify(keys, file string) error {
	body, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	raw, err := os.ReadFile(file + ".sig")
	if err != nil {
		return err
	}
	return check(keys, body, string(raw))
}

func check(keys string, body []byte, raw string) error {
	sig, err := b64.DecodeString(string(bytes.TrimSpace([]byte(raw))))
	if err != nil {
		return errors.New("signature is malformed")
	}
	for _, k := range strings.FieldsFunc(keys, func(r rune) bool { return r == ',' || r == ' ' || r == '\n' || r == '\r' }) {
		pub, err := b64.DecodeString(k)
		if err != nil || len(pub) != ed25519.PublicKeySize {
			return fmt.Errorf("invalid public key %q", k)
		}
		if ed25519.Verify(pub, body, sig) {
			return nil
		}
	}
	return errors.New("signature does not match")
}

func run(args []string) error {
	usage := errors.New("usage: signrelease keygen|pubkey [-key FILE] | sign [-key FILE] FILE | verify -pub KEYS FILE | seal [-key FILE] IN OUT | open -pub KEYS FILE")
	if len(args) == 0 {
		return usage
	}
	flags := flag.NewFlagSet(args[0], flag.ContinueOnError)
	keyFile := flags.String("key", defaultKey(), "private key file")
	pub := flags.String("pub", "", "trusted public keys, comma separated")
	if err := flags.Parse(args[1:]); err != nil {
		return err
	}
	want := map[string]int{"keygen": 0, "pubkey": 0, "sign": 1, "verify": 1, "seal": 2, "open": 1}
	if n, ok := want[args[0]]; !ok || flags.NArg() != n {
		return usage
	}
	switch args[0] {
	case "open":
		body, err := open(*pub, flags.Arg(0))
		if err != nil {
			return err
		}
		_, err = os.Stdout.Write(body)
		return err
	case "verify":
		return verify(*pub, flags.Arg(0))
	case "keygen":
		if *keyFile == "" {
			return errors.New("pass -key FILE")
		}
		p, err := keygen(*keyFile)
		if err == nil {
			fmt.Fprintln(os.Stderr, "created", *keyFile)
			fmt.Println(p)
		}
		return err
	}
	key, err := load(*keyFile)
	if err != nil {
		return err
	}
	if args[0] == "pubkey" {
		fmt.Println(public(key))
		return nil
	}
	if args[0] == "seal" {
		return seal(key, flags.Arg(0), flags.Arg(1))
	}
	return sign(key, flags.Arg(0))
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
