//go:build release

package main

import (
	"flag"
	"io"
	"testing"
)

func TestReleaseFlags(t *testing.T) {
	for _, arg := range []string{"--selftest=x.js", "--min-free-gb=0"} {
		flags := flag.NewFlagSet("t", flag.ContinueOnError)
		flags.SetOutput(io.Discard)
		devFlags(flags)
		if flags.Parse([]string{arg}) == nil {
			t.Errorf("accepted %s", arg)
		}
	}
	saved := defaultSource
	defer func() { defaultSource = saved }()
	defaultSource = "https://example.com/rel"
	for _, ok := range []string{defaultSource, "http://127.0.0.1:8000"} {
		if checkSource(ok) != nil {
			t.Errorf("rejected %s", ok)
		}
	}
	for _, bad := range []string{"", "https://evil.example", "http://127.0.0.1@evil.example"} {
		if checkSource(bad) == nil {
			t.Errorf("accepted %s", bad)
		}
	}
}
