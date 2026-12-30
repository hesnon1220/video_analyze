//go:build !release

package main

import (
	"flag"
	"path/filepath"
	"strconv"
)

const sourceHelp = "元件下載來源"

// devOptions exist only in development builds.
type devOptions struct {
	minFree  float64
	selftest string
}

func devFlags(flags *flag.FlagSet) *devOptions {
	o := &devOptions{}
	flags.Float64Var(&o.minFree, "min-free-gb", -1, "開跑前要求的剩餘空間")
	flags.StringVar(&o.selftest, "selftest", "", "")
	return o
}

func (o *devOptions) args() []string {
	var args []string
	if o.minFree >= 0 {
		args = append(args, "--min-free-gb", strconv.FormatFloat(o.minFree, 'f', -1, 64))
	}
	if o.selftest != "" {
		abs, _ := filepath.Abs(o.selftest)
		args = append(args, "--selftest", abs)
	}
	return args
}

func checkSource(string) error { return nil }
