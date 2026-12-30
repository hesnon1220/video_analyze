//go:build release

package main

import (
	"errors"
	"flag"
	"net/url"
)

const sourceHelp = ""

// Release builds carry no development options.
type devOptions struct{ selftest string }

func devFlags(*flag.FlagSet) *devOptions { return &devOptions{} }

func (*devOptions) args() []string { return nil }

// checkSource lets the shipped launcher be tested against a local server before publishing.
// Manifests from there still need a valid signature.
func checkSource(source string) error {
	if source == defaultSource {
		return nil
	}
	if u, err := url.Parse(source); err == nil && isLoopback(u) {
		return nil
	}
	return errors.New("這個版本不能變更下載來源")
}
