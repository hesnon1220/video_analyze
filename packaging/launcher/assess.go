package main

import (
	"fmt"
	"strings"
)

const (
	levelOK    = "ok"
	levelWarn  = "warn"
	levelBlock = "block"

	runtimeCPU  = "runtime-cpu"
	runtimeCUDA = "runtime-cuda"

	// An "8 GB" machine reports somewhat less once firmware and integrated graphics take their share.
	minMemory = 7 * gib
	// A "6 GB" card reports slightly under 6 GiB.
	minGPUMemory = 5632 << 20
	minGPUFree   = 1536 << 20
	minCompute   = "7.5" // CUDA 13 needs Turing or newer
	minDriver    = "580" // CUDA 13
	// Releases of the 4.x series ship CUDA 12, which runs on older drivers.
	legacyDriver = "550"
	legacyMajor  = 4
)

type Finding struct {
	Level   string `json:"level"`
	Topic   string `json:"topic"`
	Message string `json:"message"`
}

type Assessment struct {
	Level     string    `json:"level"`
	Runtime   string    `json:"runtime"`
	GPUUsable bool      `json:"gpu_usable"`
	Findings  []Finding `json:"findings"`
}

func gb(n uint64) string { return fmt.Sprintf("%.1f GB", float64(n)/gib) }

// gpuProblem explains why the first NVIDIA GPU cannot be used; inference always takes that one.
func gpuProblem(hw Hardware) string { return gpuProblemFor(hw, minDriver) }

func gpuProblemFor(hw Hardware, driver string) string {
	for _, g := range hw.GPUs {
		if g.Vendor != "nvidia" {
			continue
		}
		switch {
		case g.Driver == "":
			return "找不到 NVIDIA 驅動程式"
		case !versionAtLeast(g.Driver, driver):
			return fmt.Sprintf("NVIDIA 驅動 %s 太舊，需要 %s 以上", g.Driver, driver)
		case !versionAtLeast(g.Compute, minCompute):
			return fmt.Sprintf("%s 的架構不在支援範圍（需要 GTX 16 或 RTX 20 系列以上）", g.Name)
		case g.Total < minGPUMemory:
			return fmt.Sprintf("%s 的顯示記憶體只有 %s，需要 6 GB 以上", g.Name, gb(g.Total))
		}
		return ""
	}
	return "沒有 NVIDIA 顯示卡"
}

func firstNvidia(hw Hardware) GPU {
	for _, g := range hw.GPUs {
		if g.Vendor == "nvidia" {
			return g
		}
	}
	return GPU{}
}

// assess grades the machine. installBytes is the space still needed for components.
func assess(hw Hardware, installBytes uint64) Assessment {
	return assessFor(hw, installBytes, minDriver)
}

// assessInstalled grades the machine for the release about to run. A 4.x GPU runtime,
// whether waiting to be updated or restored by a rollback, keeps its own driver requirement.
func assessInstalled(hw Hardware, cur Current) Assessment {
	if v, ok := parseVersion(cur.App); ok && v.major() == legacyMajor && strings.HasPrefix(cur.Runtime, "cuda") {
		return assessFor(hw, 0, legacyDriver)
	}
	return assess(hw, 0)
}

func assessFor(hw Hardware, installBytes uint64, driver string) Assessment {
	a := Assessment{Level: levelOK, Runtime: runtimeCPU, Findings: []Finding{}}
	add := func(level, topic, format string, args ...any) {
		a.Findings = append(a.Findings, Finding{level, topic, fmt.Sprintf(format, args...)})
		if level == levelBlock || a.Level == levelOK {
			a.Level = level
		}
	}

	if hw.OS.Arch != "amd64" {
		add(levelBlock, "os", "不支援 %s 架構的處理器，需要 x86-64。", hw.OS.Arch)
	}
	switch hw.OS.Family {
	case "windows":
		if hw.OS.Build < 19045 {
			add(levelBlock, "os", "需要 Windows 10 22H2 或 Windows 11，請先更新 Windows。")
		}
	case "linux":
		if !versionAtLeast(hw.OS.Glibc, "2.35") {
			add(levelBlock, "os", "需要 glibc 2.35 以上（目前為 %s），例如 Ubuntu 22.04 或更新的版本。", orUnknown(hw.OS.Glibc))
		}
	default:
		add(levelBlock, "os", "不支援這個作業系統。")
	}

	switch {
	case hw.Memory.Total == 0:
		add(levelWarn, "memory", "無法取得記憶體大小，將以最保守的設定執行。")
	case hw.Memory.Total < minMemory:
		add(levelBlock, "memory", "記憶體只有 %s，至少需要 8 GB。", gb(hw.Memory.Total))
	case hw.Memory.Available < 3*gib:
		add(levelWarn, "memory", "目前可用記憶體只有 %s，開始剪輯前請先關閉其他程式。", gb(hw.Memory.Available))
	case hw.Memory.Total < 15*gib:
		add(levelWarn, "memory", "記憶體 %s，將降低同時處理的數量。", gb(hw.Memory.Total))
	}

	if hw.CPU.Usable < 4 {
		add(levelWarn, "cpu", "可用的處理器執行緒只有 %d 條，處理會比較慢。", hw.CPU.Usable)
	}
	if !hw.CPU.AVX2 {
		add(levelWarn, "cpu", "處理器不支援 AVX2 指令集，推論會比較慢。")
	}
	if hw.CPU.Load >= 80 {
		add(levelWarn, "cpu", "處理器目前負載 %.0f%%，將減少使用量。", hw.CPU.Load)
	}

	if problem := gpuProblemFor(hw, driver); problem != "" {
		add(levelWarn, "gpu", "%s，將使用 CPU 運算。", problem)
	} else {
		a.Runtime, a.GPUUsable = runtimeCUDA, true
		if g := firstNvidia(hw); g.Free < minGPUFree {
			a.GPUUsable = false
			add(levelWarn, "gpu", "顯示記憶體目前只剩 %s，這次改用 CPU 運算。", gb(g.Free))
		}
	}

	if !hw.Disk.Writable {
		add(levelBlock, "disk", "無法寫入程式所在的資料夾。請把整個資料夾移到有寫入權限的位置，不要放在 Program Files 或壓縮檔內。")
	} else if !hw.DataDisk.Writable {
		add(levelBlock, "disk", "無法寫入資料資料夾，請確認該位置存在且有寫入權限。")
	}
	if hw.Disk.NoExec {
		add(levelBlock, "disk", "這個磁碟禁止執行程式（noexec），請把資料夾移到其他磁碟。")
	}
	if installBytes > 0 && hw.Disk.Free < installBytes {
		add(levelBlock, "disk", "安裝需要 %s，磁碟只剩 %s。請清出空間或改用其他存放位置。", gb(installBytes), gb(hw.Disk.Free))
	} else if hw.DataDisk.Free < 40*gib {
		add(levelWarn, "disk", "資料磁碟只剩 %s，建議保留 40 GB 以上。空間不足時不會開始剪輯。", gb(hw.DataDisk.Free))
	}
	if hw.Disk.Network || hw.DataDisk.Network {
		add(levelWarn, "disk", "資料夾位於網路磁碟，建議移到本機磁碟。")
	}
	if hw.Disk.Synced || hw.DataDisk.Synced {
		add(levelWarn, "disk", "資料夾似乎在雲端同步範圍內，大量中間檔會被上傳，建議移到不同步的位置。")
	}
	if hw.Disk.Removable || hw.DataDisk.Removable {
		add(levelWarn, "disk", "資料夾位於卸除式磁碟，執行期間請勿拔除。")
	}
	if hw.DataDisk.Kind == "hdd" {
		add(levelWarn, "disk", "資料位於傳統硬碟，將減少同時讀取的數量。")
	}
	if fs := strings.ToLower(hw.DataDisk.Filesystem); fs == "fat32" || fs == "vfat" || fs == "fat" {
		add(levelWarn, "disk", "FAT32 磁碟單一檔案不能超過 4 GB，建議改用 NTFS 或 ext4。")
	}
	if hw.OS.Family == "windows" && hw.Path.Length > 100 {
		add(levelWarn, "path", "資料夾路徑太長（%d 字元），建議移到較短的路徑，例如 D:\\AutoAMV。", hw.Path.Length)
	}
	if hw.Path.Special {
		add(levelWarn, "path", "資料夾路徑含有特殊符號，若發生問題請改用一般字元的路徑。")
	}
	if hw.OnBattery {
		add(levelWarn, "power", "目前使用電池，將降低負載。長時間剪輯建議接上電源。")
	}
	return a
}

func orUnknown(s string) string {
	if s == "" {
		return "未知"
	}
	return s
}

func runtimeLabel(name string) string {
	if name == runtimeCUDA {
		return "GPU 加速版"
	}
	return "CPU 版"
}

func summary(hw Hardware, a Assessment) string {
	var b strings.Builder
	fmt.Fprintf(&b, "系統：%s\n", hw.OS.Name)
	fmt.Fprintf(&b, "處理器：%s（%d 核心 / %d 執行緒）\n", orUnknown(hw.CPU.Model), hw.CPU.Physical, hw.CPU.Logical)
	fmt.Fprintf(&b, "記憶體：%s，可用 %s\n", gb(hw.Memory.Total), gb(hw.Memory.Available))
	for _, g := range hw.GPUs {
		fmt.Fprintf(&b, "顯示卡：%s", g.Name)
		if g.Total > 0 {
			fmt.Fprintf(&b, "（%s）", gb(g.Total))
		}
		b.WriteString("\n")
	}
	fmt.Fprintf(&b, "磁碟剩餘：%s\n", gb(hw.DataDisk.Free))
	for _, f := range a.Findings {
		mark := "提醒"
		if f.Level == levelBlock {
			mark = "無法執行"
		}
		fmt.Fprintf(&b, "[%s] %s\n", mark, f.Message)
	}
	return b.String()
}
