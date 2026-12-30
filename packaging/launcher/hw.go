package main

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const gib = 1 << 30

// Hardware describes the machine. It holds no serial numbers, host or user names.
type Hardware struct {
	OS        OSInfo   `json:"os"`
	CPU       CPUInfo  `json:"cpu"`
	Memory    MemInfo  `json:"memory"`
	GPUs      []GPU    `json:"gpus"`
	Disk      DiskInfo `json:"disk"`
	DataDisk  DiskInfo `json:"data_disk"`
	Path      PathInfo `json:"path"`
	OnBattery bool     `json:"on_battery"`
	Network   string   `json:"network,omitempty"`
}

type OSInfo struct {
	Family  string `json:"family"`
	Name    string `json:"name"`
	Build   int    `json:"build,omitempty"`
	Glibc   string `json:"glibc,omitempty"`
	Arch    string `json:"arch"`
	Virtual bool   `json:"virtual"`
	Display string `json:"display,omitempty"`
}

type CPUInfo struct {
	Model    string  `json:"model"`
	Physical int     `json:"physical"`
	Logical  int     `json:"logical"`
	Usable   int     `json:"usable"`
	AVX2     bool    `json:"avx2"`
	Load     float64 `json:"load_percent"`
}

type MemInfo struct {
	Total     uint64 `json:"total"`
	Available uint64 `json:"available"`
}

type GPU struct {
	Vendor  string `json:"vendor"`
	Name    string `json:"name"`
	Total   uint64 `json:"memory_total"`
	Free    uint64 `json:"memory_free"`
	Driver  string `json:"driver,omitempty"`
	Compute string `json:"compute,omitempty"`
}

type DiskInfo struct {
	Total      uint64 `json:"total"`
	Free       uint64 `json:"free"`
	Filesystem string `json:"filesystem"`
	Kind       string `json:"kind"` // ssd, hdd or unknown
	Writable   bool   `json:"writable"`
	Network    bool   `json:"network"`
	Removable  bool   `json:"removable"`
	Synced     bool   `json:"synced"`
	NoExec     bool   `json:"noexec"`
}

type PathInfo struct {
	Length  int  `json:"length"`
	Special bool `json:"special"`
}

func detect(home, data string) Hardware {
	hw := detectPlatform(home, data)
	hw.Path = inspectPath(home)
	if hw.GPUs == nil {
		hw.GPUs = []GPU{}
	}
	if hw.CPU.Usable <= 0 || hw.CPU.Usable > hw.CPU.Logical {
		hw.CPU.Usable = hw.CPU.Logical
	}
	if hw.CPU.Physical <= 0 || hw.CPU.Physical > hw.CPU.Logical {
		hw.CPU.Physical = hw.CPU.Logical
	}
	return hw
}

func inspectPath(p string) PathInfo {
	return PathInfo{Length: len([]rune(p)), Special: strings.ContainsAny(p, "%!^&'\"`;$#[]{}*?<>|")}
}

func isSynced(p string) bool {
	for _, part := range strings.FieldsFunc(strings.ToLower(p), func(r rune) bool { return r == '/' || r == '\\' }) {
		for _, name := range []string{"onedrive", "dropbox", "google drive", "googledrive", "icloud", "nextcloud", "owncloud", "megasync", "syncthing", "pcloud"} {
			if strings.HasPrefix(part, name) {
				return true
			}
		}
	}
	return false
}

func looksVirtual(text string) bool {
	text = strings.ToLower(text)
	for _, name := range []string{"vmware", "virtualbox", "innotek", "kvm", "qemu", "xen", "virtual machine", "parallels", "bochs"} {
		if strings.Contains(text, name) {
			return true
		}
	}
	return false
}

func vendorName(id uint32) string {
	switch id {
	case 0x10de:
		return "nvidia"
	case 0x1002, 0x1022:
		return "amd"
	case 0x8086:
		return "intel"
	}
	return "other"
}

// existing returns p or its nearest existing parent.
func existing(p string) string {
	for {
		if _, err := os.Stat(p); err == nil {
			return p
		}
		parent := filepath.Dir(p)
		if parent == p {
			return p
		}
		p = parent
	}
}

func writable(dir string) bool {
	f, err := os.CreateTemp(dir, ".write-test-*")
	if err != nil {
		return false
	}
	f.Close()
	os.Remove(f.Name())
	return true
}

// versionAtLeast compares dotted versions.
func versionAtLeast(have, want string) bool {
	a, b := strings.Split(have, "."), strings.Split(want, ".")
	if _, err := strconv.Atoi(a[0]); err != nil {
		return false
	}
	for i := range b {
		x := 0
		if i < len(a) {
			x, _ = strconv.Atoi(a[i])
		}
		y, _ := strconv.Atoi(b[i])
		if x != y {
			return x > y
		}
	}
	return true
}
