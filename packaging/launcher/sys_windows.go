package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

var (
	kernel32 = syscall.NewLazyDLL("kernel32.dll")
	user32   = syscall.NewLazyDLL("user32.dll")
)

//go:uintptrescapes
func call(p *syscall.LazyProc, args ...uintptr) uintptr {
	if p.Find() != nil {
		return 0
	}
	r, _, _ := p.Call(args...)
	return r
}

func k32(name string) *syscall.LazyProc { return kernel32.NewProc(name) }

func wide(s string) *uint16 {
	p, _ := syscall.UTF16PtrFromString(s)
	return p
}

func cstring(b []byte) string {
	for i, c := range b {
		if c == 0 {
			return string(b[:i])
		}
	}
	return string(b)
}

func regString(key, name string) string {
	var h syscall.Handle
	if syscall.RegOpenKeyEx(syscall.HKEY_LOCAL_MACHINE, wide(key), 0, syscall.KEY_READ, &h) != nil {
		return ""
	}
	defer syscall.RegCloseKey(h)
	buf := make([]uint16, 512)
	size := uint32(len(buf) * 2)
	var kind uint32
	if syscall.RegQueryValueEx(h, wide(name), nil, &kind, (*byte)(unsafe.Pointer(&buf[0])), &size) != nil {
		return ""
	}
	return strings.TrimSpace(syscall.UTF16ToString(buf))
}

func systemDir() string {
	buf := make([]uint16, 300)
	call(k32("GetSystemDirectoryW"), uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
	return syscall.UTF16ToString(buf)
}

func detectPlatform(home, data string) Hardware {
	hw := Hardware{OS: windowsVersion()}
	const bios = `HARDWARE\DESCRIPTION\System\BIOS`
	hw.OS.Virtual = looksVirtual(regString(bios, "SystemManufacturer") + " " + regString(bios, "SystemProductName"))
	hw.CPU = windowsCPU()

	var mem struct {
		Length, Load                                   uint32
		Total, Avail, PageTotal, PageAvail, V1, V2, V3 uint64
	}
	mem.Length = uint32(unsafe.Sizeof(mem))
	if call(k32("GlobalMemoryStatusEx"), uintptr(unsafe.Pointer(&mem))) != 0 {
		hw.Memory = MemInfo{Total: mem.Total, Available: mem.Avail}
	}

	hw.GPUs = windowsGPUs()
	hw.Disk = windowsDisk(home)
	hw.DataDisk = hw.Disk
	if existing(data) != home {
		hw.DataDisk = windowsDisk(existing(data))
	}
	hw.DataDisk.Synced = isSynced(data)

	var power struct {
		AC, Flag, Percent, Saver uint8
		Life, Full               uint32
	}
	if call(k32("GetSystemPowerStatus"), uintptr(unsafe.Pointer(&power))) != 0 {
		hw.OnBattery = power.AC == 0
	}
	return hw
}

func windowsVersion() OSInfo {
	var v struct {
		Size, Major, Minor, Build, Platform uint32
		CSD                                 [128]uint16
	}
	v.Size = uint32(unsafe.Sizeof(v))
	call(syscall.NewLazyDLL("ntdll.dll").NewProc("RtlGetVersion"), uintptr(unsafe.Pointer(&v)))
	name := "Windows 10"
	if v.Build >= 22000 {
		name = "Windows 11"
	}
	info := OSInfo{Family: "windows", Name: fmt.Sprintf("%s (%d)", name, v.Build), Build: int(v.Build), Arch: "amd64"}
	var process, native uint16
	self, _ := syscall.GetCurrentProcess()
	if call(k32("IsWow64Process2"), uintptr(self), uintptr(unsafe.Pointer(&process)), uintptr(unsafe.Pointer(&native))) != 0 && native == 0xAA64 {
		info.Arch = "arm64"
	}
	return info
}

func windowsCPU() CPUInfo {
	c := CPUInfo{Model: regString(`HARDWARE\DESCRIPTION\System\CentralProcessor\0`, "ProcessorNameString")}
	c.Logical = int(call(k32("GetActiveProcessorCount"), 0xFFFF))
	c.AVX2 = call(k32("IsProcessorFeaturePresent"), 40) != 0

	var size uint32
	query := k32("GetLogicalProcessorInformationEx")
	call(query, 0, 0, uintptr(unsafe.Pointer(&size)))
	if size > 0 {
		buf := make([]byte, size)
		if call(query, 0, uintptr(unsafe.Pointer(&buf[0])), uintptr(unsafe.Pointer(&size))) != 0 {
			for at := 0; at+8 <= len(buf); {
				n := int(binary.LittleEndian.Uint32(buf[at+4:]))
				if n == 0 {
					break
				}
				c.Physical++
				at += n
			}
		}
	}
	var mine, all uintptr
	self, _ := syscall.GetCurrentProcess()
	if call(k32("GetProcessAffinityMask"), uintptr(self), uintptr(unsafe.Pointer(&mine)), uintptr(unsafe.Pointer(&all))) != 0 && mine != all {
		c.Usable = bits.OnesCount64(uint64(mine))
	}
	times := func() (uint64, uint64) {
		var idle, kernel, user uint64
		call(k32("GetSystemTimes"), uintptr(unsafe.Pointer(&idle)), uintptr(unsafe.Pointer(&kernel)), uintptr(unsafe.Pointer(&user)))
		return idle, kernel + user
	}
	i1, t1 := times()
	time.Sleep(300 * time.Millisecond)
	i2, t2 := times()
	if t2 > t1 {
		c.Load = math.Round(1000*(1-float64(i2-i1)/float64(t2-t1))) / 10
	}
	return c
}

func nvmlGPUs() []GPU {
	lib := filepath.Join(systemDir(), "nvml.dll")
	if _, err := os.Stat(lib); err != nil {
		lib = filepath.Join(os.Getenv("ProgramW6432"), "NVIDIA Corporation", "NVSMI", "nvml.dll")
		if _, err := os.Stat(lib); err != nil || !filepath.IsAbs(lib) {
			return nil
		}
	}
	dll := syscall.NewLazyDLL(lib)
	if dll.Load() != nil {
		return nil
	}
	nv := func(name string) *syscall.LazyProc { return dll.NewProc(name) }
	if !nvOK(nv("nvmlInit_v2")) {
		return nil
	}
	defer nvOK(nv("nvmlShutdown"))
	buf := make([]byte, 128)
	driver := ""
	if nvOK(nv("nvmlSystemGetDriverVersion"), uintptr(unsafe.Pointer(&buf[0])), 96) {
		driver = cstring(buf)
	}
	var count int32
	var gpus []GPU
	if !nvOK(nv("nvmlDeviceGetCount_v2"), uintptr(unsafe.Pointer(&count))) {
		return nil
	}
	for i := 0; i < int(count); i++ {
		var handle uintptr
		if !nvOK(nv("nvmlDeviceGetHandleByIndex_v2"), uintptr(i), uintptr(unsafe.Pointer(&handle))) {
			continue
		}
		g := GPU{Vendor: "nvidia", Name: "NVIDIA GPU", Driver: driver}
		clear(buf)
		if nvOK(nv("nvmlDeviceGetName"), handle, uintptr(unsafe.Pointer(&buf[0])), 96) {
			g.Name = cstring(buf)
		}
		var mem [3]uint64
		if nvOK(nv("nvmlDeviceGetMemoryInfo"), handle, uintptr(unsafe.Pointer(&mem))) {
			g.Total, g.Free = mem[0], mem[1]
		}
		var major, minor int32
		if nvOK(nv("nvmlDeviceGetCudaComputeCapability"), handle, uintptr(unsafe.Pointer(&major)), uintptr(unsafe.Pointer(&minor))) {
			g.Compute = fmt.Sprintf("%d.%d", major, minor)
		}
		gpus = append(gpus, g)
	}
	return gpus
}

//go:uintptrescapes
func nvOK(p *syscall.LazyProc, args ...uintptr) bool {
	if p.Find() != nil {
		return false
	}
	r, _, _ := p.Call(args...)
	return uint32(r) == 0
}

// com calls method index of a COM object.
//
//go:uintptrescapes
func com(obj unsafe.Pointer, index int, args ...uintptr) uintptr {
	table := *(*unsafe.Pointer)(obj)
	fn := *(*uintptr)(unsafe.Add(table, index*8))
	r, _, _ := syscall.SyscallN(fn, append([]uintptr{uintptr(obj)}, args...)...)
	return r
}

func detectGPUs() []GPU { return windowsGPUs() }

func windowsGPUs() []GPU {
	gpus := nvmlGPUs()
	haveNvidia := len(gpus) > 0
	create := syscall.NewLazyDLL(filepath.Join(systemDir(), "dxgi.dll")).NewProc("CreateDXGIFactory1")
	if create.Find() != nil {
		return gpus
	}
	iid := syscall.GUID{Data1: 0x770aae78, Data2: 0xf26f, Data3: 0x4dba, Data4: [8]byte{0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}}
	var factory unsafe.Pointer
	if call(create, uintptr(unsafe.Pointer(&iid)), uintptr(unsafe.Pointer(&factory))) != 0 || factory == nil {
		return gpus
	}
	defer com(factory, 2)
	seen := map[string]bool{}
	for i := 0; i < 16; i++ {
		var adapter unsafe.Pointer
		if com(factory, 12, uintptr(i), uintptr(unsafe.Pointer(&adapter))) != 0 || adapter == nil {
			break
		}
		var d struct {
			Desc                        [128]uint16
			Vendor, Device, SubSys, Rev uint32
			Video, System, Shared       uintptr
			LuidLow, LuidHigh, Flags, _ uint32
		}
		ok := com(adapter, 10, uintptr(unsafe.Pointer(&d))) == 0
		com(adapter, 2)
		name := syscall.UTF16ToString(d.Desc[:])
		vendor := vendorName(d.Vendor)
		if !ok || d.Flags&2 != 0 || d.Vendor == 0x1414 || seen[name] || (vendor == "nvidia" && haveNvidia) {
			continue
		}
		seen[name] = true
		gpus = append(gpus, GPU{Vendor: vendor, Name: name, Total: uint64(d.Video)})
	}
	return gpus
}

func windowsDisk(dir string) DiskInfo {
	d := DiskInfo{Kind: "unknown", Writable: writable(dir), Synced: isSynced(dir)}
	root := make([]uint16, 1024)
	if call(k32("GetVolumePathNameW"), uintptr(unsafe.Pointer(wide(dir))), uintptr(unsafe.Pointer(&root[0])), 1024) == 0 {
		return d
	}
	var free, total, all uint64
	if call(k32("GetDiskFreeSpaceExW"), uintptr(unsafe.Pointer(&root[0])), uintptr(unsafe.Pointer(&free)),
		uintptr(unsafe.Pointer(&total)), uintptr(unsafe.Pointer(&all))) != 0 {
		d.Free, d.Total = free, total
	}
	fs := make([]uint16, 64)
	if call(k32("GetVolumeInformationW"), uintptr(unsafe.Pointer(&root[0])), 0, 0, 0, 0, 0, uintptr(unsafe.Pointer(&fs[0])), 64) != 0 {
		d.Filesystem = syscall.UTF16ToString(fs)
	}
	switch call(k32("GetDriveTypeW"), uintptr(unsafe.Pointer(&root[0]))) {
	case 2:
		d.Removable = true
	case 4:
		d.Network = true
	case 3:
		volume := strings.TrimSuffix(syscall.UTF16ToString(root), `\`)
		if len(volume) != 2 {
			break
		}
		h, err := syscall.CreateFile(wide(`\\.\`+volume), 0, syscall.FILE_SHARE_READ|syscall.FILE_SHARE_WRITE, nil, syscall.OPEN_EXISTING, 0, 0)
		if err != nil {
			break
		}
		defer syscall.CloseHandle(h)
		query := [3]uint32{7} // StorageDeviceSeekPenaltyProperty
		var out [3]uint32
		var n uint32
		if syscall.DeviceIoControl(h, 0x2D1400, (*byte)(unsafe.Pointer(&query)), 12, (*byte)(unsafe.Pointer(&out)), 12, &n, nil) == nil && n >= 9 {
			d.Kind = "ssd"
			if out[2]&0xff != 0 {
				d.Kind = "hdd"
			}
		}
	}
	return d
}

func lockFile(p string) (*os.File, error) {
	h, err := syscall.CreateFile(wide(p), syscall.GENERIC_READ|syscall.GENERIC_WRITE, 0, nil, syscall.OPEN_ALWAYS, syscall.FILE_ATTRIBUTE_NORMAL, 0)
	if err != nil {
		return nil, err
	}
	return os.NewFile(uintptr(h), p), nil
}

type group struct{ job uintptr }

func prepareChild(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: 0x08000000} // no console window
}

// adopt ties the backend and its tools to the launcher's lifetime.
func adopt(cmd *exec.Cmd) *group {
	job := call(k32("CreateJobObjectW"), 0, 0)
	if job == 0 {
		return &group{}
	}
	var info [144]byte
	// Kill on close; the window may break away so that browsers it opens survive.
	binary.LittleEndian.PutUint32(info[16:], 0x2000|0x0800)
	call(k32("SetInformationJobObject"), job, 9, uintptr(unsafe.Pointer(&info[0])), 144)
	h, err := syscall.OpenProcess(0x0101, false, uint32(cmd.Process.Pid))
	if err == nil {
		call(k32("AssignProcessToJobObject"), job, uintptr(h))
		syscall.CloseHandle(h)
	}
	return &group{job}
}

func (g *group) kill() {
	if g.job != 0 {
		call(k32("TerminateJobObject"), g.job, 1)
		syscall.CloseHandle(syscall.Handle(g.job))
		g.job = 0
	}
}

func pythonPath(rt string) string { return filepath.Join(rt, "python.exe") }

func diskAt(dir string) DiskInfo { return windowsDisk(dir) }

func hideWindow(cmd *exec.Cmd) { prepareChild(cmd) }

// handoff starts the launcher now at exe. With wait it stays until that one ends,
// so a caller reading this process's output keeps its pipe.
func handoff(exe, nonce string, wait bool) (int, error) {
	cmd := exec.Command(exe, os.Args[1:]...)
	cmd.Env = append(os.Environ(), handoffEnv+"="+nonce)
	if validHandle(os.Stdout) {
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
		if validHandle(os.Stdin) {
			cmd.Stdin = os.Stdin
		}
	}
	allowFocus()
	if err := cmd.Start(); err != nil {
		return 1, err
	}
	if !wait {
		cmd.Process.Release()
		return 0, nil
	}
	g := adopt(cmd)
	defer g.kill()
	err := cmd.Wait()
	var exit *exec.ExitError
	if errors.As(err, &exit) {
		return exit.ExitCode(), nil
	}
	return 0, err
}
