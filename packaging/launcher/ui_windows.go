package main

import (
	"os"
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

func (u *UI) showProgress() {
	if !u.console && call(k32("AllocConsole")) != 0 {
		u.allocated = openConsole()
		u.console = u.allocated
	}
}

func (u *UI) hideProgress() {
	if u.allocated {
		call(k32("FreeConsole"))
		u.allocated, u.console = false, false
	}
}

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
