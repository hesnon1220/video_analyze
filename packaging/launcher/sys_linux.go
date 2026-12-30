package main

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func read(p string) string {
	b, _ := os.ReadFile(p)
	return strings.TrimSpace(string(b))
}

func detectPlatform(home, data string) Hardware {
	hw := Hardware{}
	hw.OS = OSInfo{Family: "linux", Name: "Linux", Arch: runtime.GOARCH, Glibc: glibcVersion()}
	for _, line := range strings.Split(read("/etc/os-release"), "\n") {
		if v, ok := strings.CutPrefix(line, "PRETTY_NAME="); ok {
			hw.OS.Name = strings.Trim(v, `"`)
		}
	}
	hw.OS.Virtual = looksVirtual(read("/sys/class/dmi/id/sys_vendor") + " " + read("/sys/class/dmi/id/product_name"))
	switch {
	case os.Getenv("WAYLAND_DISPLAY") != "":
		hw.OS.Display = "wayland"
	case os.Getenv("DISPLAY") != "":
		hw.OS.Display = "x11"
	default:
		hw.OS.Display = "none"
	}

	hw.CPU = parseCPUInfo(read("/proc/cpuinfo"))
	hw.CPU.Usable = runtime.NumCPU()
	group := cgroupDir()
	if q := cgroupCPUs(group); q > 0 && q < hw.CPU.Usable {
		hw.CPU.Usable = q
	}
	idle1, total1 := cpuTimes()
	time.Sleep(300 * time.Millisecond)
	idle2, total2 := cpuTimes()
	if total2 > total1 {
		hw.CPU.Load = math.Round(1000*(1-float64(idle2-idle1)/float64(total2-total1))) / 10
	}

	hw.Memory = parseMemInfo(read("/proc/meminfo"))
	if limit, err := strconv.ParseUint(read(group+"/memory.max"), 10, 64); err == nil && limit < hw.Memory.Total {
		used, _ := strconv.ParseUint(read(group+"/memory.current"), 10, 64)
		for _, line := range strings.Split(read(group+"/memory.stat"), "\n") {
			if v, ok := strings.CutPrefix(line, "inactive_file "); ok {
				cache, _ := strconv.ParseUint(v, 10, 64)
				used -= min(used, cache)
			}
		}
		hw.Memory.Total = limit
		free := uint64(0)
		if used < limit {
			free = limit - used
		}
		hw.Memory.Available = min(hw.Memory.Available, free)
	}

	hw.GPUs = linuxGPUs()
	hw.Disk = linuxDisk(home)
	hw.DataDisk = hw.Disk
	if existing(data) != home {
		hw.DataDisk = linuxDisk(existing(data))
	}
	hw.DataDisk.Synced = isSynced(data)

	supplies, _ := filepath.Glob("/sys/class/power_supply/*")
	for _, s := range supplies {
		if read(s+"/type") == "Battery" && read(s+"/scope") != "Device" && read(s+"/status") == "Discharging" {
			hw.OnBattery = true
		}
	}
	return hw
}

func cgroupDir() string {
	for _, line := range strings.Split(read("/proc/self/cgroup"), "\n") {
		if v, ok := strings.CutPrefix(line, "0::"); ok {
			return filepath.Join("/sys/fs/cgroup", v)
		}
	}
	return "/sys/fs/cgroup"
}

func cgroupCPUs(dir string) int {
	var quota, period float64
	if n, _ := fmt.Sscanf(read(dir+"/cpu.max"), "%f %f", &quota, &period); n == 2 && period > 0 {
		return int(math.Ceil(quota / period))
	}
	return 0
}

var glibcPattern = regexp.MustCompile(`(?:release version|stable release version) (\d+\.\d+)`)

func glibcVersion() string {
	for _, lib := range []string{"/lib/x86_64-linux-gnu/libc.so.6", "/lib64/libc.so.6", "/usr/lib/libc.so.6", "/usr/lib64/libc.so.6"} {
		b, err := os.ReadFile(lib)
		if err != nil {
			continue
		}
		if i := bytes.Index(b, []byte("GNU C Library")); i >= 0 {
			if m := glibcPattern.FindSubmatch(b[i:min(len(b), i+300)]); m != nil {
				return string(m[1])
			}
		}
	}
	return ""
}

func parseCPUInfo(text string) CPUInfo {
	c := CPUInfo{}
	cores := map[string]bool{}
	socket := ""
	for _, line := range strings.Split(text, "\n") {
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		k, v = strings.TrimSpace(k), strings.TrimSpace(v)
		switch k {
		case "processor":
			c.Logical++
		case "model name":
			c.Model = v
		case "physical id":
			socket = v
		case "core id":
			cores[socket+"/"+v] = true
		case "flags":
			c.AVX2 = strings.Contains(" "+v+" ", " avx2 ")
		}
	}
	c.Physical = len(cores)
	return c
}

func parseMemInfo(text string) MemInfo {
	m := MemInfo{}
	for _, line := range strings.Split(text, "\n") {
		f := strings.Fields(line)
		if len(f) < 2 {
			continue
		}
		n, _ := strconv.ParseUint(f[1], 10, 64)
		switch f[0] {
		case "MemTotal:":
			m.Total = n << 10
		case "MemAvailable:":
			m.Available = n << 10
		}
	}
	return m
}

func cpuTimes() (idle, total uint64) {
	line, _, _ := strings.Cut(read("/proc/stat"), "\n")
	f := strings.Fields(line)
	for i := 1; i < len(f) && i <= 8; i++ {
		n, _ := strconv.ParseUint(f[i], 10, 64)
		total += n
		if i == 4 || i == 5 {
			idle += n
		}
	}
	return
}

func detectGPUs() []GPU { return linuxGPUs() }

func linuxGPUs() []GPU {
	var gpus []GPU
	// The static launcher cannot load NVML, so it asks the driver's own tool at fixed locations.
	for _, tool := range []string{"/usr/bin/nvidia-smi", "/usr/local/nvidia/bin/nvidia-smi", "/run/current-system/sw/bin/nvidia-smi"} {
		if _, err := os.Stat(tool); err != nil {
			continue
		}
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		cmd := exec.CommandContext(ctx, tool, "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap", "--format=csv,noheader,nounits")
		cmd.Env = []string{"LC_ALL=C"}
		out, err := cmd.Output()
		cancel()
		if err == nil {
			gpus = parseNvidiaSMI(string(out))
		}
		break
	}
	haveNvidia := len(gpus) > 0
	cards, _ := filepath.Glob("/sys/class/drm/card[0-9]*/device")
	for _, card := range cards {
		id, err := strconv.ParseUint(strings.TrimPrefix(read(card+"/vendor"), "0x"), 16, 32)
		if err != nil {
			continue
		}
		g := GPU{Vendor: vendorName(uint32(id))}
		if g.Vendor == "nvidia" && haveNvidia {
			continue
		}
		g.Name = map[string]string{"nvidia": "NVIDIA GPU", "amd": "AMD GPU", "intel": "Intel GPU", "other": "GPU"}[g.Vendor]
		g.Total, _ = strconv.ParseUint(read(card+"/mem_info_vram_total"), 10, 64)
		gpus = append(gpus, g)
	}
	return gpus
}

func parseNvidiaSMI(out string) []GPU {
	var gpus []GPU
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		f := strings.Split(line, ",")
		if len(f) != 5 {
			continue
		}
		for i := range f {
			f[i] = strings.TrimSpace(f[i])
		}
		total, _ := strconv.ParseUint(f[1], 10, 64)
		free, _ := strconv.ParseUint(f[2], 10, 64)
		gpus = append(gpus, GPU{Vendor: "nvidia", Name: f[0], Total: total << 20, Free: free << 20, Driver: f[3], Compute: f[4]})
	}
	return gpus
}

type mount struct{ dev, point, fstype, source, opts string }

func findMount(mountinfo, dir string) mount {
	var best mount
	unescape := strings.NewReplacer(`\040`, " ", `\011`, "\t", `\134`, `\`)
	sc := bufio.NewScanner(strings.NewReader(mountinfo))
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		left, right, ok := strings.Cut(sc.Text(), " - ")
		l, r := strings.Fields(left), strings.Fields(right)
		if !ok || len(l) < 6 || len(r) < 2 {
			continue
		}
		point := unescape.Replace(l[4])
		if inside(point, dir) && len(point) >= len(best.point) {
			best = mount{l[2], point, r[0], unescape.Replace(r[1]), l[5]}
		}
	}
	return best
}

func linuxDisk(dir string) DiskInfo {
	d := DiskInfo{Kind: "unknown", Writable: writable(dir), Synced: isSynced(dir)}
	var st syscall.Statfs_t
	if syscall.Statfs(dir, &st) == nil {
		d.Total = st.Blocks * uint64(st.Bsize)
		d.Free = st.Bavail * uint64(st.Bsize)
	}
	if real, err := filepath.EvalSymlinks(dir); err == nil {
		dir = real
	}
	m := findMount(read("/proc/self/mountinfo"), dir)
	d.Filesystem = m.fstype
	d.NoExec = strings.Contains(","+m.opts+",", ",noexec,")
	for _, fs := range []string{"nfs", "cifs", "smb", "fuse.sshfs", "9p", "ceph", "glusterfs", "afs"} {
		d.Network = d.Network || strings.HasPrefix(m.fstype, fs)
	}
	dev := "/sys/dev/block/" + m.dev
	if _, err := os.Stat(dev); err != nil && strings.HasPrefix(m.source, "/dev/") {
		src, _ := filepath.EvalSymlinks(m.source)
		dev = "/sys/class/block/" + filepath.Base(src)
	}
	if real, err := filepath.EvalSymlinks(dev); err == nil {
		if _, err := os.Stat(real + "/partition"); err == nil {
			real = filepath.Dir(real)
		}
		switch read(real + "/queue/rotational") {
		case "0":
			d.Kind = "ssd"
		case "1":
			d.Kind = "hdd"
		}
		d.Removable = read(real+"/removable") == "1"
	}
	return d
}

func lockFile(p string) (*os.File, error) {
	f, err := os.OpenFile(p, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}

type group struct{ pid int }

func prepareChild(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true, Pdeathsig: syscall.SIGTERM}
}

func adopt(cmd *exec.Cmd) *group { return &group{cmd.Process.Pid} }

func (g *group) kill() { syscall.Kill(-g.pid, syscall.SIGKILL) }

func pythonPath(rt string) string { return filepath.Join(rt, "bin", "python3") }

func diskAt(dir string) DiskInfo { return linuxDisk(dir) }

func hideWindow(cmd *exec.Cmd) {}

// handoff replaces this process with the launcher now at exe.
func handoff(exe, nonce string, wait bool) (int, error) {
	return 1, syscall.Exec(exe, append([]string{exe}, os.Args[1:]...), append(os.Environ(), handoffEnv+"="+nonce))
}
