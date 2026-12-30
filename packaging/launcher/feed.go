package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// Releases live side by side as <root>/v<version>/. The signed list of them is <root>/updates/updates.json.
const (
	feedPath = "updates/updates.json"
	feedKind = "autoamv-updates"
)

type semver struct {
	num [3]int
	pre []string
}

var semverPattern = regexp.MustCompile(`^(\d{1,6})\.(\d{1,6})\.(\d{1,6})(?:-([0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*))?$`)

func parseVersion(s string) (semver, bool) {
	m := semverPattern.FindStringSubmatch(s)
	if m == nil || len(s) > 40 {
		return semver{}, false
	}
	var v semver
	for i := range v.num {
		v.num[i], _ = strconv.Atoi(m[i+1])
	}
	if m[4] != "" {
		v.pre = strings.Split(m[4], ".")
	}
	return v, true
}

func (v semver) major() int       { return v.num[0] }
func (v semver) prerelease() bool { return len(v.pre) > 0 }

func cmpInt(a, b int) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

func (v semver) compare(o semver) int {
	for i := range v.num {
		if c := cmpInt(v.num[i], o.num[i]); c != 0 {
			return c
		}
	}
	if v.prerelease() != o.prerelease() {
		if v.prerelease() {
			return -1
		}
		return 1
	}
	for i := 0; i < len(v.pre) && i < len(o.pre); i++ {
		a, aerr := strconv.Atoi(v.pre[i])
		b, berr := strconv.Atoi(o.pre[i])
		var c int
		switch {
		case aerr == nil && berr == nil:
			c = cmpInt(a, b)
		case aerr == nil:
			c = -1
		case berr == nil:
			c = 1
		default:
			c = strings.Compare(v.pre[i], o.pre[i])
		}
		if c != 0 {
			return c
		}
	}
	return cmpInt(len(v.pre), len(o.pre))
}

func newer(a, b string) bool {
	x, ok1 := parseVersion(a)
	y, ok2 := parseVersion(b)
	return ok1 && ok2 && x.compare(y) > 0
}

type Feed struct {
	Kind   string `json:"kind"`
	Serial int64  `json:"serial"`
	// ReportURL receives error reports. "off" disables them; empty keeps the built-in address.
	ReportURL string        `json:"report_url,omitempty"`
	Releases  []FeedRelease `json:"releases"`
}

type FeedRelease struct {
	Version string `json:"version"`
}

type envelope struct {
	Payload   string `json:"payload"`
	Signature string `json:"signature"`
}

// feedRoot returns the folder holding every release, or nil when source is a standalone folder.
func feedRoot(source string) *Source {
	if source == "" {
		return nil
	}
	s, err := newSource(source, publicKeys)
	if err != nil {
		return nil
	}
	return s.parent()
}

func (s *Source) parent() *Source {
	dir := strings.TrimSuffix(s.base.Path, "/")
	tag, ok := strings.CutPrefix(path.Base(dir), "v")
	if !ok {
		return nil
	}
	if _, ok := parseVersion(tag); !ok {
		return nil
	}
	return s.at(path.Dir(dir))
}

func (s *Source) at(dir string) *Source {
	u := *s.base
	u.Path, u.RawPath = strings.TrimSuffix(dir, "/")+"/", ""
	c := *s
	c.base = &u
	return &c
}

func (s *Source) release(v string) *Source { return s.at(s.base.Path + "v" + v) }

func (s *Source) openFeed(body []byte) (*Feed, error) {
	var e envelope
	if json.Unmarshal(body, &e) != nil {
		return nil, errors.New("無法讀取版本清單")
	}
	payload, err := base64.StdEncoding.DecodeString(e.Payload)
	if err != nil {
		return nil, errors.New("無法讀取版本清單")
	}
	if len(s.keys) > 0 && !s.trusted(payload, e.Signature) {
		return nil, errors.New("版本清單的簽章不正確，已停止更新")
	}
	var f Feed
	if json.Unmarshal(payload, &f) != nil || f.Kind != feedKind || f.Serial <= 0 {
		return nil, errors.New("無法讀取版本清單")
	}
	return &f, nil
}

func feedCache(home string) string { return filepath.Join(home, "state", "update-feed.json") }

func cachedFeed(s *Source, home string) *Feed {
	body, err := os.ReadFile(feedCache(home))
	if err != nil {
		return nil
	}
	f, _ := s.openFeed(body)
	return f
}

// fetchFeed downloads the list and refuses one older than what was seen before.
func fetchFeed(ctx context.Context, s *Source, home string) (*Feed, error) {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	body, err := s.small(ctx, feedPath)
	if err != nil {
		return nil, err
	}
	f, err := s.openFeed(body)
	if err != nil {
		return nil, err
	}
	if old := cachedFeed(s, home); old != nil && f.Serial < old.Serial {
		return nil, errors.New("收到過期的版本清單，已停止更新")
	}
	tmp := feedCache(home) + ".tmp"
	if os.WriteFile(tmp, body, 0o644) == nil {
		replaceFile(tmp, feedCache(home))
	}
	return f, nil
}

// pick chooses the newest release this installation may move to.
// Prereleases follow anything newer. Stable releases ignore prereleases and
// only move on their own to a higher major version.
func (f *Feed) pick(current string) (target string, automatic bool) {
	cur, ok := parseVersion(current)
	if !ok {
		return "", false
	}
	best := cur
	for _, r := range f.Releases {
		v, ok := parseVersion(r.Version)
		if !ok || (v.prerelease() && !cur.prerelease()) || v.compare(best) <= 0 {
			continue
		}
		best, target = v, r.Version
	}
	if target == "" {
		return "", false
	}
	return target, cur.prerelease() || best.major() > cur.major()
}

// feedEndpoint applies the signed report address.
func feedEndpoint(f *Feed, s *Source, fallback, override string) string {
	if override != "" || f == nil || f.ReportURL == "" {
		return fallback
	}
	if f.ReportURL == "off" {
		return ""
	}
	u, err := url.Parse(f.ReportURL)
	if err != nil || (u.Scheme != "https" && !isLoopback(s.base)) || strings.ContainsAny(f.ReportURL, " \r\n") {
		return fallback
	}
	return reportEndpoint(f.ReportURL, "", "")
}
