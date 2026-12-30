package main

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestReportEndpoint(t *testing.T) {
	for _, c := range [][4]string{
		{"", "", "", ""},
		{"", "https://h.example/rel/", "", "https://h.example/rel/errors"},
		{"off", "https://h.example", "", ""},
		{"", "https://github.com/o/r/releases/download/v4.0.0", "", ""},
		{"https://r.example/errors", "https://github.com/o/r/releases/download/v4.0.0", "", "https://r.example/errors"},
		{"https://r.example/errors", "https://h.example", "", "https://r.example/errors"},
		{"http://r.example/errors", "", "", ""},
		{"", "", "https://evil.example/errors", ""},
		{"", "", "http://127.0.0.1:9/errors", "http://127.0.0.1:9/errors"},
	} {
		if got := reportEndpoint(c[0], c[1], c[2]); got != c[3] {
			t.Errorf("%v: got %q", c, got)
		}
	}
	var none *reporter
	none.failure("X", "y", errors.New("z"), Current{})
	none.crash(1, "missing", Current{})
}

func TestReporter(t *testing.T) {
	var got []errorReport
	status := 503
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if status < 300 {
			var rep errorReport
			json.NewDecoder(r.Body).Decode(&rep)
			got = append(got, rep)
		}
		w.WriteHeader(status)
	}))
	defer srv.Close()

	home := filepath.Join(t.TempDir(), "alice home")
	r := newReporter(home, srv.URL+"/errors")
	r.failure("InstallError", "install", errors.New("open "+filepath.Join(home, "x")+": denied https://a.example/?k=1 10.0.0.8:443"), Current{})
	queued, _ := filepath.Glob(filepath.Join(r.dir, "queue", "*.json"))
	if len(queued) != 1 {
		t.Fatal("report was not queued")
	}
	status = 202
	r.flush()
	r.failure("InstallError", "install", errors.New("open "+filepath.Join(home, "x")+": denied https://a.example/?k=1 10.0.0.8:443"), Current{})
	if len(got) != 1 {
		t.Fatalf("got %d reports", len(got))
	}
	if m := got[0].Message; strings.Contains(m, "alice") || strings.Contains(m, "example") || strings.Contains(m, "10.0.0.8") {
		t.Errorf("not scrubbed: %s", m)
	}

	log := filepath.Join(home, "launcher.log")
	os.WriteFile(log, []byte("private line\nTraceback (most recent call last):\n  File \"C:\\u\\alice\\main\\src\\auto_amv\\api\\app.py\", line 12, in create_app\n    boom()\nKeyError: 'my song'\n"), 0o644)
	r.crash(1, log, Current{App: "3.0.0"})
	if len(got) != 2 {
		t.Fatal("crash not reported")
	}
	c := got[1]
	if c.Kind != "KeyError" || len(c.Frames) != 1 || c.Frames[0].File != "auto_amv/api/app.py" ||
		strings.Contains(c.Message, "song") || c.Version != "3.0.0" {
		t.Errorf("unexpected crash report %+v", c)
	}

	writeJSON(filepath.Join(r.dir, "config.json"), map[string]bool{"enabled": false})
	r.failure("Other", "x", errors.New("y"), Current{})
	if len(got) != 2 {
		t.Error("reported while disabled")
	}
}
