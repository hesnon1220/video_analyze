package main

import "testing"

func TestLinuxParsing(t *testing.T) {
	c := parseCPUInfo("processor : 0\nmodel name : X\nphysical id : 0\ncore id : 0\nflags : sse avx2\n\nprocessor : 1\nphysical id : 0\ncore id : 0\nflags : sse avx2\n")
	if c.Logical != 2 || c.Physical != 1 || !c.AVX2 {
		t.Errorf("%+v", c)
	}
	g := parseNvidiaSMI("NVIDIA GeForce RTX 3060, 12288, 11000, 570.86.10, 8.6\n")
	if len(g) != 1 || g[0].Total != 12*gib || g[0].Compute != "8.6" {
		t.Errorf("%+v", g)
	}
	info := "1 0 8:1 / / rw - ext4 /dev/sda1 rw\n2 1 8:2 / /mnt/my\\040disk rw,noexec shared:1 - ext4 /dev/sda2 rw\n"
	if m := findMount(info, "/mnt/my disk/app"); m.dev != "8:2" {
		t.Errorf("%+v", m)
	}
	if m := findMount(info, "/home/u"); m.dev != "8:1" {
		t.Errorf("%+v", m)
	}
}
