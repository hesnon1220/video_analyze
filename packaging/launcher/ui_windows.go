package main

import (
	"os"
	"runtime"
	"syscall"
	"unsafe"
)

func validHandle(f *os.File) bool {
	h := f.Fd()
	if h == 0 || syscall.Handle(h) == syscall.InvalidHandle {
		return false
	}
	kind, err := syscall.GetFileType(syscall.Handle(h))
	return err == nil && kind != syscall.FILE_TYPE_UNKNOWN
}

func openConsole() bool {
	out, err := os.OpenFile("CONOUT$", os.O_RDWR, 0)
	if err != nil {
		return false
	}
	os.Stdout, os.Stderr = out, out
	if in, err := os.OpenFile("CONIN$", os.O_RDWR, 0); err == nil {
		os.Stdin = in
	}
	return true
}

func attachOutput() bool {
	if validHandle(os.Stdout) {
		return true
	}
	return call(k32("AttachConsole"), ^uintptr(0)&0xFFFFFFFF) != 0 && openConsole()
}

// savedStreams are the standard streams from before the progress console opened.
var savedStreams [3]*os.File

func (u *UI) showProgress() {
	if !u.console && call(k32("AllocConsole")) != 0 {
		savedStreams = [3]*os.File{os.Stdin, os.Stdout, os.Stderr}
		u.allocated = openConsole()
		u.console = u.allocated
		if !u.allocated {
			call(k32("FreeConsole"))
			return
		}
		call(k32("SetConsoleTitleW"), uintptr(unsafe.Pointer(wide("自動剪歌姬"))))
	}
}

func (u *UI) hideProgress() {
	if u.allocated {
		// The console window stays open while any handle to it is held.
		out, in := os.Stdout, os.Stdin
		os.Stdin, os.Stdout, os.Stderr = savedStreams[0], savedStreams[1], savedStreams[2]
		out.Close()
		if in != os.Stdin {
			in.Close()
		}
		u.input = nil
		call(k32("FreeConsole"))
		u.allocated, u.console = false, false
	}
}

func (u *UI) ownsProgress() bool { return u.allocated }

func box(text string, flags uintptr) uintptr {
	return call(user32.NewProc("MessageBoxW"), 0, uintptr(unsafe.Pointer(wide(text))),
		uintptr(unsafe.Pointer(wide("自動剪歌姬"))), flags|0x10000)
}

func (u *UI) dialog(text string, failure bool) {
	flags := uintptr(0x40)
	if failure {
		flags = 0x10
	}
	box(text, flags)
}

func (u *UI) askDialog(text string) bool { return box(text, 0x24) == 6 }

func (u *UI) hasDialog() bool { return !u.console }

func allowFocus() { call(user32.NewProc("AllowSetForegroundWindow"), 0xFFFFFFFF) }

func (u *UI) progress(text string) { u.say(text) }

// chooseDialog offers two actions and cancel. It returns 1, 2 or 0.
func (u *UI) chooseDialog(text, first, second string) int {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	hook := syscall.NewCallback(func(code, wparam, lparam uintptr) uintptr {
		if code == 5 { // HCBT_ACTIVATE
			set := user32.NewProc("SetDlgItemTextW")
			call(set, wparam, 6, uintptr(unsafe.Pointer(wide(first))))
			call(set, wparam, 7, uintptr(unsafe.Pointer(wide(second))))
		}
		return call(user32.NewProc("CallNextHookEx"), 0, code, wparam, lparam)
	})
	h := call(user32.NewProc("SetWindowsHookExW"), 5, hook, 0, call(k32("GetCurrentThreadId")))
	if h == 0 {
		text += "\n\n［是］" + first + "　［否］" + second
	} else {
		defer call(user32.NewProc("UnhookWindowsHookEx"), h)
	}
	switch box(text, 0x23) {
	case 6:
		return 1
	case 7:
		return 2
	}
	return 0
}

func canPickFolder() bool { return true }

// pickFolder shows the system folder chooser. It returns "" when cancelled.
func pickFolder() string {
	result := make(chan string)
	go func() {
		runtime.LockOSThread() // the thread ends with this goroutine
		result <- pickOnThread()
	}()
	return <-result
}

func pickOnThread() string {
	ole := syscall.NewLazyDLL("ole32.dll")
	call(ole.NewProc("CoInitializeEx"), 0, 2)
	defer call(ole.NewProc("CoUninitialize"))
	clsid := syscall.GUID{Data1: 0xDC1C5A9C, Data2: 0xE88A, Data3: 0x4dde, Data4: [8]byte{0xA5, 0xA1, 0x60, 0xF8, 0x2A, 0x20, 0xAE, 0xF7}}
	iid := syscall.GUID{Data1: 0xd57c7288, Data2: 0xd4ad, Data3: 0x4768, Data4: [8]byte{0xbe, 0x02, 0x9d, 0x96, 0x95, 0x32, 0xd9, 0x60}}
	var dlg unsafe.Pointer
	if int32(call(ole.NewProc("CoCreateInstance"), uintptr(unsafe.Pointer(&clsid)), 0, 1,
		uintptr(unsafe.Pointer(&iid)), uintptr(unsafe.Pointer(&dlg)))) != 0 || dlg == nil {
		return ""
	}
	defer com(dlg, 2)
	var opts uint32
	com(dlg, 10, uintptr(unsafe.Pointer(&opts)))
	com(dlg, 9, uintptr(opts|0x20|0x40|0x8)) // folders only, file system paths
	title := wide("選擇自動剪歌姬的檔案存放位置")
	com(dlg, 17, uintptr(unsafe.Pointer(title)))
	runtime.KeepAlive(title)
	// An invisible topmost owner keeps the chooser in front of the application window.
	owner := call(user32.NewProc("CreateWindowExW"), 0x8|0x80, uintptr(unsafe.Pointer(wide("STATIC"))), 0, 0x80000000, 200, 150, 0, 0, 0, 0, 0, 0)
	if owner != 0 {
		defer call(user32.NewProc("DestroyWindow"), owner)
		call(user32.NewProc("ShowWindow"), owner, 5)
		call(user32.NewProc("SetForegroundWindow"), owner)
	}
	if int32(com(dlg, 3, owner)) != 0 {
		return ""
	}
	var item unsafe.Pointer
	if int32(com(dlg, 20, uintptr(unsafe.Pointer(&item)))) != 0 || item == nil {
		return ""
	}
	defer com(item, 2)
	var name *uint16
	if int32(com(item, 5, 0x80058000, uintptr(unsafe.Pointer(&name)))) != 0 || name == nil {
		return ""
	}
	defer call(ole.NewProc("CoTaskMemFree"), uintptr(unsafe.Pointer(name)))
	n := 0
	for *(*uint16)(unsafe.Add(unsafe.Pointer(name), n*2)) != 0 {
		n++
	}
	return syscall.UTF16ToString(unsafe.Slice(name, n))
}
