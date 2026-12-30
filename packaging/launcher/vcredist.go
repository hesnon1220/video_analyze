package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
)

// The "vcredist" format is Microsoft's Visual C++ Redistributable installer. The launcher
// never runs it: it only unpacks the listed DLLs from the cabinets embedded in the file.
// Include holds exact names such as "msvcp140.dll".

var (
	cabMagic  = []byte("MSCF\x00\x00\x00\x00")
	dllName   = regexp.MustCompile(`^[a-z0-9_]+\.dll$`)
	errNoCabs = errors.New("找不到 Visual C++ 執行階段檔案")
)

func validVCRedist(d Download) bool {
	if len(d.Include) == 0 || d.Strip != 0 || len(d.Exclude) > 0 {
		return false
	}
	for _, name := range d.Include {
		if !dllName.MatchString(name) {
			return false
		}
	}
	return true
}

// cabinets returns the cabinet archives embedded in an installer.
func cabinets(data []byte) [][]byte {
	var found [][]byte
	for at := 0; at < len(data); {
		i := bytes.Index(data[at:], cabMagic)
		if i < 0 {
			break
		}
		i += at
		at = i + len(cabMagic)
		if len(data)-i < 36 {
			break
		}
		size := int64(binary.LittleEndian.Uint32(data[i+8:]))
		// Header version 1.3.
		if size < 36 || size > int64(len(data)-i) || data[i+24] != 3 || data[i+25] != 1 {
			continue
		}
		found = append(found, data[i:i+int(size)])
		at = i + int(size)
	}
	return found
}

func (a *assembler) expand(dir, cab, pattern, into string) error {
	if err := os.MkdirAll(filepath.Join(dir, into), 0o755); err != nil {
		return err
	}
	root := os.Getenv("SYSTEMROOT")
	if root == "" {
		root = `C:\Windows`
	}
	cmd := exec.CommandContext(a.ctx, filepath.Join(root, "System32", "expand.exe"), "-F:"+pattern, cab, into)
	// Relative paths keep expand.exe away from unusual characters in the folder name.
	cmd.Dir = dir
	cmd.Env = []string{"SYSTEMROOT=" + root, "TEMP=" + dir, "TMP=" + dir}
	hideWindow(cmd)
	return cmd.Run()
}

func (a *assembler) vcredist(d Download, file string) error {
	if runtime.GOOS != "windows" {
		return errors.New("這個元件只能在 Windows 上安裝")
	}
	data, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	dir, err := os.MkdirTemp(filepath.Dir(file), "vc")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)

	for i, cab := range cabinets(data) {
		outer, into := fmt.Sprintf("outer%d.cab", i), fmt.Sprintf("outer%d", i)
		if err := os.WriteFile(filepath.Join(dir, outer), cab, 0o644); err != nil {
			return err
		}
		if err := a.expand(dir, outer, "*", into); err != nil {
			if a.ctx.Err() != nil {
				return a.ctx.Err()
			}
			continue
		}
		entries, _ := os.ReadDir(filepath.Join(dir, into))
		for j, e := range entries {
			inner := filepath.Join(into, e.Name())
			if e.IsDir() || !isCabinet(filepath.Join(dir, inner)) {
				continue
			}
			out := fmt.Sprintf("inner%d-%d", i, j)
			a.expand(dir, inner, "*.dll_amd64", out)
			if a.ctx.Err() != nil {
				return a.ctx.Err()
			}
			if _, err := os.Stat(filepath.Join(dir, out, d.Include[0]+"_amd64")); err == nil {
				return a.takeDLLs(d, filepath.Join(dir, out))
			}
		}
	}
	return errNoCabs
}

func isCabinet(file string) bool {
	f, err := os.Open(file)
	if err != nil {
		return false
	}
	defer f.Close()
	head := make([]byte, len(cabMagic))
	_, err = f.Read(head)
	return err == nil && bytes.Equal(head, cabMagic)
}

func (a *assembler) takeDLLs(d Download, dir string) error {
	for _, name := range d.Include {
		body, err := os.ReadFile(filepath.Join(dir, strings.ToLower(name)+"_amd64"))
		if err != nil {
			return fmt.Errorf("%w：%s", errNoCabs, name)
		}
		if err := a.write(path.Join(d.Dest, name), bytes.NewReader(body), 0o644); err != nil {
			return err
		}
	}
	return nil
}
