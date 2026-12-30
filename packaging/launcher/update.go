package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const (
	modeAuto   = "auto"
	modeNotify = "notify"
	modeManual = "manual"

	checkEvery = 6 * time.Hour
	retryEvery = 30 * time.Minute
)

// Release is one installed or prepared set of components.
type Release struct {
	Current
	Schema int    `json:"schema,omitempty"`
	Notes  string `json:"notes,omitempty"`
	Backup string `json:"backup,omitempty"`
}

type Staged struct {
	Release
	From      string        `json:"from"`
	Automatic bool          `json:"automatic"`
	Requested bool          `json:"requested"`
	Models    string        `json:"models,omitempty"`
	Launcher  *LauncherFile `json:"launcher,omitempty"`
	// LauncherOnly installs a newer launcher first, which then fetches the rest.
	LauncherOnly bool `json:"launcher_only,omitempty"`
	Interrupted  int  `json:"interrupted,omitempty"`
	// Fallback explains why this release moves from the GPU runtime to the CPU one.
	Fallback string `json:"fallback,omitempty"`
}

func (st *Staged) fallbackBefore() string {
	if st.Fallback == "" {
		return ""
	}
	return st.Fallback + "，這個版本將改裝 CPU 版。"
}

func (st *Staged) fallbackAfter() string {
	if st.Fallback == "" {
		return ""
	}
	return st.Fallback + "，已改裝 CPU 版。"
}

// offerNotes puts the fallback ahead of the release notes, where every backend shows it.
func (st *Staged) offerNotes() string {
	why := st.fallbackBefore()
	switch {
	case why == "":
		return st.Notes
	case st.Notes == "":
		return why
	}
	return why + "\n\n" + st.Notes
}

type Notice struct {
	Kind string `json:"kind"` // installed, updated, rolledback, failed, deferred
	Text string `json:"text"`
	At   string `json:"at"`
}

// UpdateState is owned by the launcher and kept in state/update.json.
type UpdateState struct {
	Installed   Release  `json:"installed"`
	Previous    *Release `json:"previous,omitempty"`
	Staged      *Staged  `json:"staged,omitempty"`
	Skipped     string   `json:"skipped,omitempty"`
	PausedMajor int      `json:"paused_major,omitempty"`
	Paused      bool     `json:"paused,omitempty"`
	// Wanted is a version the user asked for before the launcher replaced itself.
	Wanted    string  `json:"wanted,omitempty"`
	CheckedAt string  `json:"checked_at,omitempty"`
	Notice    *Notice `json:"notice,omitempty"`
}

type updateJournal struct {
	Kind    string   `json:"kind"` // update or rollback
	From    Release  `json:"from"`
	To      Release  `json:"to"`
	Backup  string   `json:"backup"`
	Swapped bool     `json:"swapped,omitempty"`
	Handoff string   `json:"handoff,omitempty"`
	Staged  *Staged  `json:"staged,omitempty"`
	Before  *Release `json:"before,omitempty"`
}

type Offer struct {
	Version   string `json:"version"`
	Notes     string `json:"notes"`
	Published string `json:"published_at"`
	Size      int64  `json:"size"`
	Automatic bool   `json:"automatic"`
	Skipped   bool   `json:"skipped"`
}

// UpdateStatus is what the settings page shows. Written to state/update-status.json.
type UpdateStatus struct {
	Supported   bool    `json:"supported"`
	State       string  `json:"state"` // idle, checking, available, downloading, ready, error
	Current     string  `json:"current"`
	Launcher    string  `json:"launcher"`
	Prerelease  bool    `json:"prerelease"`
	CheckedAt   string  `json:"checked_at"`
	Offer       *Offer  `json:"offer"`
	Done        int64   `json:"done"`
	Total       int64   `json:"total"`
	Step        string  `json:"step"`
	Error       string  `json:"error"`
	Deferred    bool    `json:"deferred"`
	Requested   bool    `json:"requested"`
	Previous    string  `json:"previous"`
	RestoresOld bool    `json:"restores_backup"`
	CanRollback bool    `json:"can_rollback"`
	Paused      bool    `json:"paused"`
	PausedMajor int     `json:"paused_major"`
	Notice      *Notice `json:"notice"`
}

type updateCommand struct {
	Action  string `json:"action"`
	Version string `json:"version,omitempty"`
}

func stateFile(home, name string) string { return filepath.Join(home, "state", name) }

func stamp() string { return time.Now().UTC().Format(time.RFC3339) }

func loadUpdates(home string) UpdateState {
	var s UpdateState
	readJSON(stateFile(home, "update.json"), &s)
	return s
}

func (s *UpdateState) save(home string) error { return writeJSON(stateFile(home, "update.json"), s) }

func (s *UpdateState) note(kind, format string, args ...any) {
	s.Notice = &Notice{kind, fmt.Sprintf(format, args...), stamp()}
}

func updateMode(home string) string {
	var c struct {
		Mode string `json:"mode"`
	}
	readJSON(stateFile(home, "update-settings.json"), &c)
	if c.Mode == modeNotify || c.Mode == modeManual {
		return c.Mode
	}
	return modeAuto
}

func (s *UpdateState) allowed(target string) bool {
	v, ok := parseVersion(target)
	return ok && target != s.Skipped && !(s.Paused && v.major() <= s.PausedMajor)
}

func present(home string, c Current) bool {
	root := storageRoot(home)
	for kind, id := range map[string]string{"app": c.App, "runtime": c.Runtime, "tools": c.Tools} {
		if !safeID.MatchString(id) || !exists(filepath.Join(root, "components", kind, id)) {
			return false
		}
	}
	return true
}

// supportsUpdates tells whether a backend understands the update protocol.
func supportsUpdates(home string, c Current) bool {
	return exists(filepath.Join(storageRoot(home), "components", "app", c.App, "main", "src", "auto_amv", "desktop", "updates.py"))
}

func stagedModels(home string) string { return filepath.Join(storageRoot(home), "updates", "models") }

func nonce() string {
	b := make([]byte, 8)
	rand.Read(b)
	return hex.EncodeToString(b)
}

// recordInstall remembers a fresh installation.
func recordInstall(home string, m *Manifest, cur Current) {
	s := loadUpdates(home)
	s.Installed = Release{Current: cur, Schema: m.DataSchema, Notes: m.Notes}
	s.Staged = nil
	s.save(home)
}

// beginUpdate switches to the staged release. The journal lets any later start undo it.
func beginUpdate(home, exe string, cur Current, requested bool) (*updateJournal, error) {
	s := loadUpdates(home)
	if s.Installed.Current != cur {
		s.Installed = Release{Current: cur}
		s.save(home)
	}
	st := s.Staged
	if st == nil {
		return nil, nil
	}
	if st.From != cur.App || !newer(st.App, cur.App) {
		s.Staged = nil
		s.save(home)
		return nil, nil
	}
	if !requested && !st.Requested && (updateMode(home) != modeAuto || !st.Automatic || !s.allowed(st.App)) {
		return nil, nil
	}
	st.Requested = st.Requested || requested
	if unfinishedJobs(home) {
		s.note("deferred", "還有未完成的工作，%s 會在工作完成後的下次啟動時套用。", st.App)
		s.Staged = st
		s.save(home)
		return nil, nil
	}
	if st.Launcher != nil && versionAtLeast(version, st.Launcher.Version) {
		st.Launcher = nil
	}
	if st.LauncherOnly {
		s.Staged = nil
		if st.Launcher == nil {
			s.Wanted = st.App
			return nil, s.save(home)
		}
		if err := swapLauncher(home, exe, *st.Launcher); err != nil {
			s.Skipped = st.App
			s.note("failed", "無法更新啟動程式，繼續使用 %s：%v", cur.App, err)
			return nil, s.save(home)
		}
		s.Wanted = st.App
		if err := s.save(home); err != nil {
			restoreLauncher(home, exe)
			return nil, err
		}
		return &updateJournal{Kind: "launcher", Swapped: true, Handoff: nonce()}, nil
	}
	models := stagedModels(home)
	if present(home, st.Current) && !supportsUpdates(home, st.Current) {
		s.Staged, s.Skipped = nil, st.App
		s.note("failed", "%s 不支援自動更新，繼續使用 %s。", st.App, cur.App)
		return nil, s.save(home)
	}
	if st.Models != "" && installed(location(home, "models"), Component{SHA256: st.Models}) {
		st.Models = "" // merged by an interrupted attempt
	}
	if !present(home, st.Current) || (st.Models != "" && !installed(models, Component{SHA256: st.Models})) {
		s.Staged = nil
		s.note("failed", "下載的 %s 不完整，稍後會重新下載。", st.App)
		return nil, s.save(home)
	}

	name := "before-" + st.App
	if err := makeBackup(home, name); err != nil {
		s.note("failed", "無法備份設定，這次沒有更新：%v", err)
		return nil, s.save(home)
	}
	j := &updateJournal{Kind: "update", From: s.Installed, To: st.Release, Backup: name, Staged: st, Before: s.Previous}
	j.From.Backup = name
	if st.Launcher != nil {
		j.Swapped, j.Handoff = true, nonce()
	}
	if err := writeJSON(stateFile(home, "update-journal.json"), j); err != nil {
		return nil, err
	}
	if st.Launcher != nil {
		if err := swapLauncher(home, exe, *st.Launcher); err != nil {
			// The application itself can still be updated.
			j.Swapped, j.Handoff = false, ""
			if err := writeJSON(stateFile(home, "update-journal.json"), j); err != nil {
				return nil, err
			}
		}
	}
	var err error
	if st.Models != "" {
		target := location(home, "models")
		if err = os.MkdirAll(target, 0o755); err == nil {
			err = mergeInto(models, target)
		}
		os.RemoveAll(models)
		st.Models = ""
	}
	if err == nil {
		err = writeJSON(stateFile(home, "current.json"), st.Current)
	}
	if err != nil {
		return nil, undoUpdate(home, exe, j, "無法切換到新版本", false)
	}
	return j, nil
}

func canRollback(home string, s UpdateState) bool {
	p := s.Previous
	if p == nil || !present(home, p.Current) || !supportsUpdates(home, p.Current) {
		return false
	}
	return p.Schema == s.Installed.Schema || (safeID.MatchString(p.Backup) && exists(backupDir(home, p.Backup)))
}

func beginRollback(home, exe string, cur Current) (*updateJournal, error) {
	s := loadUpdates(home)
	if !canRollback(home, s) {
		s.note("failed", "找不到可回復的上一個版本。")
		return nil, s.save(home)
	}
	if unfinishedJobs(home) {
		s.note("deferred", "還有未完成的工作，這次沒有回復。")
		return nil, s.save(home)
	}
	name := "rollback-" + cur.App
	if err := makeBackup(home, name); err != nil {
		s.note("failed", "無法備份設定，這次沒有回復：%v", err)
		return nil, s.save(home)
	}
	to := *s.Previous
	to.Backup = ""
	j := &updateJournal{Kind: "rollback", From: s.Installed, To: to, Backup: name, Before: s.Previous}
	if err := writeJSON(stateFile(home, "update-journal.json"), j); err != nil {
		return nil, err
	}
	var err error
	if to.Schema != s.Installed.Schema {
		err = restoreBackup(home, s.Previous.Backup)
	}
	if err == nil {
		err = writeJSON(stateFile(home, "current.json"), to.Current)
	}
	if err != nil {
		return nil, undoUpdate(home, exe, j, "無法切換到上一個版本", false)
	}
	return j, nil
}

func commitUpdate(home string, j *updateJournal) error {
	s := loadUpdates(home)
	s.Installed, s.Staged, s.Wanted = j.To, nil, ""
	if j.Kind == "rollback" {
		v, _ := parseVersion(j.From.App)
		s.Previous, s.Paused, s.PausedMajor = nil, true, v.major()
		s.note("rolledback", "已回復到 %s，並暫停自動更新。", j.To.App)
	} else {
		from := j.From
		s.Previous, s.Skipped, s.Paused, s.PausedMajor = &from, "", false, 0
		why := ""
		if j.Staged != nil {
			why = j.Staged.fallbackAfter()
		}
		s.note("updated", "已更新到 %s。%s", j.To.App, why)
	}
	if err := s.save(home); err != nil {
		return err
	}
	return os.Remove(stateFile(home, "update-journal.json"))
}

// undoUpdate returns to the release in use before the switch. With retry the download is kept for next time.
func undoUpdate(home, exe string, j *updateJournal, reason string, retry bool) error {
	if !present(home, j.From.Current) {
		return fmt.Errorf("更新沒有完成，而且找不到原本的 %s。請重新下載程式。", j.From.App)
	}
	if err := restoreBackup(home, j.Backup); err != nil {
		return fmt.Errorf("無法還原更新前的資料：%w\n備份位於 %s", err, backupDir(home, j.Backup))
	}
	if err := writeJSON(stateFile(home, "current.json"), j.From.Current); err != nil {
		return err
	}
	if j.Swapped && exists(oldLauncher(home)) {
		if err := restoreLauncher(home, exe); err != nil {
			return fmt.Errorf("無法還原啟動程式：%w", err)
		}
	}
	s := loadUpdates(home)
	s.Installed, s.Previous, s.Wanted = j.From, j.Before, ""
	s.Installed.Backup = ""
	switch {
	case retry && j.Staged != nil:
		s.Staged = j.Staged
	case j.Kind == "rollback":
		s.Staged = nil
		s.note("failed", "%s，繼續使用 %s。", reason, j.From.App)
	default:
		s.Staged, s.Skipped = nil, j.To.App
		s.note("failed", "%s %s，已回到 %s。可在「設定 > 更新」重試。", j.To.App, reason, j.From.App)
	}
	if err := s.save(home); err != nil {
		return err
	}
	if err := os.Remove(stateFile(home, "update-journal.json")); err != nil {
		return err
	}
	os.RemoveAll(backupDir(home, j.Backup))
	return nil
}

// recoverUpdate handles a journal left behind. It returns the journal when this
// process was started by the launcher it replaces and should carry on.
func recoverUpdate(home, exe, handoffNonce string) (*updateJournal, error) {
	var j updateJournal
	if err := readJSON(stateFile(home, "update-journal.json"), &j); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, nil
		}
		return nil, fmt.Errorf("無法讀取更新紀錄：%w", err)
	}
	if root := storageRoot(home); !exists(root) {
		return nil, fmt.Errorf("找不到檔案存放位置：%s\n\n請接回該磁碟後再試一次。", root)
	}
	if handoffNonce != "" && j.Handoff == handoffNonce {
		j.Handoff = ""
		return &j, writeJSON(stateFile(home, "update-journal.json"), j)
	}
	// One interruption may be a power cut or a closed window. A second one counts as a failure.
	retry := false
	if j.Staged != nil && j.Staged.Interrupted == 0 {
		j.Staged.Interrupted++
		retry = true
	}
	return nil, undoUpdate(home, exe, &j, "更新中途中斷", retry)
}

// cleanUpdates removes components and backups nothing refers to.
func cleanUpdates(home string, keepDownloads bool) {
	cur, ok := ready(home)
	if !ok || exists(stateFile(home, "update-journal.json")) {
		return
	}
	s := loadUpdates(home)
	keep := map[string]bool{}
	hold := func(c Current) {
		keep["app/"+c.App], keep["runtime/"+c.Runtime], keep["tools/"+c.Tools] = true, true, true
	}
	hold(cur)
	if s.Previous != nil {
		hold(s.Previous.Current)
	}
	if s.Staged != nil {
		hold(s.Staged.Current)
	}
	root := storageRoot(home)
	if !keepDownloads {
		for _, kind := range []string{"app", "runtime", "tools"} {
			dir := filepath.Join(root, "components", kind)
			entries, _ := os.ReadDir(dir)
			for _, e := range entries {
				p := filepath.Join(dir, e.Name())
				if !e.IsDir() || keep[kind+"/"+e.Name()] {
					continue
				}
				// Only folders this launcher installed.
				if exists(filepath.Join(p, ".installed")) || strings.HasSuffix(e.Name(), ".staging") || strings.HasSuffix(e.Name(), ".trash") {
					trash := p
					if !strings.HasSuffix(p, ".trash") && os.Rename(p, p+".trash") == nil {
						trash = p + ".trash"
					}
					os.RemoveAll(trash)
				}
			}
		}
		updates := filepath.Join(root, "updates")
		entries, _ := os.ReadDir(updates)
		for _, e := range entries {
			if e.Name() == "models" && s.Staged != nil && s.Staged.Models != "" {
				continue
			}
			os.RemoveAll(filepath.Join(updates, e.Name()))
		}
		os.Remove(updates)
	}
	backups := filepath.Join(location(home, "userdata"), "backups")
	entries, _ := os.ReadDir(backups)
	for _, e := range entries {
		n := e.Name()
		if s.Previous != nil && n == s.Previous.Backup {
			continue
		}
		if strings.HasPrefix(n, "before-") || strings.HasPrefix(n, "rollback-") {
			os.RemoveAll(filepath.Join(backups, n))
		}
	}
	tidyLauncher(home, s.Staged != nil && s.Staged.Launcher != nil)
}

// checkHealth confirms that the backend now serving is the expected release.
func checkHealth(address, want string) error {
	u, err := url.Parse(address)
	if err != nil || u.Scheme != "http" || u.Hostname() != "127.0.0.1" {
		return errors.New("後端回報的位址不正確")
	}
	client := &http.Client{Timeout: 60 * time.Second, Transport: &http.Transport{}}
	resp, err := client.Get("http://" + u.Host + "/api/health")
	if err != nil {
		return fmt.Errorf("健康檢查失敗：%w", err)
	}
	defer resp.Body.Close()
	var h struct {
		Status  string `json:"status"`
		Version string `json:"version"`
		FFmpeg  bool   `json:"ffmpeg"`
	}
	if resp.StatusCode != 200 || json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&h) != nil {
		return fmt.Errorf("健康檢查失敗（%d）", resp.StatusCode)
	}
	if h.Status != "ok" || !h.FFmpeg || h.Version != want {
		return fmt.Errorf("健康檢查未通過（版本 %s）", h.Version)
	}
	return nil
}

// nextUpdate applies what the settings page asked for or what was prepared earlier.
func nextUpdate(home, exe string, cur Current) (*updateJournal, error) {
	var req updateCommand
	file := stateFile(home, "update-request.json")
	readJSON(file, &req)
	os.Remove(file)
	if req.Action == "rollback" {
		return beginRollback(home, exe, cur)
	}
	return beginUpdate(home, exe, cur, req.Action == "apply")
}

// newestForInstall lets an old download install the release it would update to anyway.
func newestForInstall(ctx context.Context, root *Source, feed *Feed, src *Source, m *Manifest) (*Source, *Manifest) {
	if feed == nil {
		return src, m
	}
	target, automatic := feed.pick(m.Version)
	if !automatic {
		return src, m
	}
	next := root.release(target)
	found, err := next.manifest(ctx)
	if err != nil || found.Version != target {
		return src, m
	}
	if app, ok := found.find("app"); !ok || app.ID != target {
		return src, m
	}
	return next, found
}

// ---- background work while the backend runs ----

type Updater struct {
	home     string
	src      *Source
	cur      Current
	onFeed   func(*Feed)
	onFail   func(where string, err error)
	onLog    func(string)
	gpus     func() []GPU
	logged   string
	commands chan updateCommand
	cancel   context.CancelFunc
	done     chan struct{}

	mu     sync.Mutex
	status UpdateStatus
	shown  time.Time
}

func newUpdater(home string, src *Source, cur Current) *Updater {
	v, _ := parseVersion(cur.App)
	return &Updater{home: home, src: src, cur: cur, commands: make(chan updateCommand, 4), gpus: detectGPUs,
		status: UpdateStatus{Supported: true, State: "idle", Current: cur.App, Launcher: version, Prerelease: v.prerelease()}}
}

func (u *Updater) publish(change func(*UpdateStatus)) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if change != nil {
		change(&u.status)
	}
	writeJSON(stateFile(u.home, "update-status.json"), u.status)
	u.shown = time.Now()
}

// sync copies the lasting state into the status.
func (u *Updater) sync(s UpdateState) {
	u.publish(func(st *UpdateStatus) {
		st.CheckedAt, st.Notice, st.Paused, st.PausedMajor = s.CheckedAt, s.Notice, s.Paused, s.PausedMajor
		st.Previous, st.RestoresOld, st.CanRollback = "", false, canRollback(u.home, s)
		if s.Previous != nil {
			st.Previous = s.Previous.App
			st.RestoresOld = s.Previous.Schema != s.Installed.Schema
		}
		st.Requested = s.Staged != nil && s.Staged.Requested
		if s.Staged != nil {
			st.State = "ready"
			st.Offer = &Offer{Version: s.Staged.App, Notes: s.Staged.offerNotes(), Automatic: s.Staged.Automatic}
			st.Deferred = s.Notice != nil && s.Notice.Kind == "deferred"
		} else {
			st.Deferred = false
		}
	})
}

func (u *Updater) start(parent context.Context) {
	os.Remove(stateFile(u.home, "update-command.json"))
	u.sync(loadUpdates(u.home))
	ctx, cancel := context.WithCancel(parent)
	u.cancel, u.done = cancel, make(chan struct{})
	go func() {
		defer close(u.done)
		u.loop(ctx)
	}()
}

func (u *Updater) stop() {
	if u.cancel != nil {
		u.cancel()
		<-u.done
		u.cancel = nil
	}
}

// poll picks up a command left by the backend.
func (u *Updater) poll() {
	file := stateFile(u.home, "update-command.json")
	var c updateCommand
	if readJSON(file, &c) != nil {
		return
	}
	// Show the work as started before the command disappears.
	if c.Action == "check" || c.Action == "download" || c.Action == "resume" {
		u.publish(func(st *UpdateStatus) {
			if st.State != "ready" && st.State != "downloading" {
				st.State, st.Error = "checking", ""
			}
		})
	}
	os.Remove(file)
	select {
	case u.commands <- c:
	default:
	}
}

func (u *Updater) loop(ctx context.Context) {
	s := loadUpdates(u.home)
	// Unfinished downloads are kept so they can resume.
	cleanUpdates(u.home, s.Staged == nil && s.Skipped == "")
	next := time.NewTimer(0)
	defer next.Stop()
	for {
		var c updateCommand
		select {
		case <-ctx.Done():
			return
		case <-next.C:
			c.Action = "auto"
		case c = <-u.commands:
		}
		wait := checkEvery
		if err := u.handle(ctx, c); err != nil {
			if ctx.Err() != nil {
				return
			}
			wait = retryEvery
			if s := loadUpdates(u.home); s.Staged == nil {
				u.publish(func(st *UpdateStatus) { st.State, st.Error, st.Step = "error", err.Error(), "" })
			} else {
				u.sync(s)
			}
		}
		next.Reset(wait)
	}
}

func (u *Updater) handle(ctx context.Context, c updateCommand) error {
	s := loadUpdates(u.home)
	switch c.Action {
	case "resume":
		s.Paused, s.PausedMajor, s.Skipped = false, 0, ""
		s.save(u.home)
		u.sync(s)
		c.Action = "auto"
	case "clean":
		s.Previous = nil
		s.save(u.home)
		cleanUpdates(u.home, false)
		u.sync(s)
		return nil
	case "dismiss":
		s.Notice = nil
		s.save(u.home)
		u.sync(s)
		return nil
	case "auto", "check", "download":
	default:
		return nil
	}
	mode := updateMode(u.home)
	quiet := c.Action == "auto"
	if s.Staged == nil {
		u.publish(func(st *UpdateStatus) { st.State, st.Error, st.Step = "checking", "", "" })
	}

	// The list also carries the report address, so it is read even in manual mode.
	feed, err := fetchFeed(ctx, u.src, u.home)
	var status statusError
	if errors.As(err, &status) && status == 404 {
		feed, err = &Feed{}, nil // nothing published for updating yet
	}
	if err != nil {
		if quiet && mode == modeManual {
			if s.Staged == nil {
				u.publish(func(st *UpdateStatus) { st.State = "idle" })
			}
			return nil
		}
		return err
	}
	if u.onFeed != nil && feed.Kind != "" {
		u.onFeed(feed)
	}
	if quiet && mode == modeManual && s.Wanted == "" {
		if s.Staged == nil {
			u.publish(func(st *UpdateStatus) { st.State, st.Offer = "idle", nil })
		}
		return nil
	}

	s.CheckedAt = stamp()
	s.save(u.home)
	u.sync(s)
	target, automatic := feed.pick(u.cur.App)
	if target == "" {
		if s.Staged != nil { // withdrawn
			s.Staged = nil
			s.save(u.home)
			cleanUpdates(u.home, false)
		}
		u.publish(func(st *UpdateStatus) { st.State, st.Offer, st.Deferred = "idle", nil, false })
		return nil
	}
	if s.Staged != nil && s.Staged.App == target {
		return nil
	}
	requested := c.Action == "download" || s.Wanted == target
	if c.Action == "download" && c.Version != "" && c.Version != target {
		requested = false // a newer one appeared meanwhile; show it first
	}

	src := u.src.release(target)
	m, err := src.signedManifest(ctx)
	if err != nil {
		return u.failed("update manifest", err)
	}
	if m.Version != target {
		return u.failed("update manifest", errors.New("元件清單的版本與版本清單不符"))
	}
	offer := &Offer{Version: target, Notes: m.Notes, Published: m.PublishedAt, Automatic: automatic, Skipped: target == s.Skipped}
	st := &Staged{Release: Release{Current: Current{App: target}, Schema: m.DataSchema, Notes: m.Notes},
		From: u.cur.App, Automatic: automatic, Requested: requested, Launcher: m.newerLauncher()}

	var list, todo []Component
	if m.needsNewerLauncher() {
		if st.Launcher == nil {
			return fmt.Errorf("%s 需要較新的啟動程式，請重新下載自動剪歌姬", target)
		}
		if s.Wanted == target {
			s.Wanted = ""
			s.save(u.home)
			return fmt.Errorf("%s 需要較新的啟動程式，請重新下載自動剪歌姬", target)
		}
		st.LauncherOnly = true
		offer.Size = st.Launcher.Size
	} else {
		if err := m.validate(); err != nil {
			return u.failed("update manifest", err)
		}
		var want string
		want, st.Fallback = u.runtimeFor(m)
		offer.Notes = st.offerNotes()
		if why := st.fallbackBefore(); why != "" && u.onLog != nil && u.logged != target+why {
			u.logged = target + why
			u.onLog(fmt.Sprintf("更新到 %s：%s", target, why))
		}
		if list, _, err = m.choose(want); err != nil {
			return u.failed("update manifest", err)
		}
		st.Current = currentOf(list)
		if st.App != target {
			return u.failed("update manifest", errors.New("元件清單的主程式版本不符"))
		}
		root, models := storageRoot(u.home), location(u.home, "models")
		for _, comp := range pending(root, models, list) {
			dir := componentDir(root, models, comp)
			if comp.Name != "models" && exists(dir) {
				// Never replace a folder in use or kept for rollback.
				if dir == filepath.Join(root, "components", "app", u.cur.App) ||
					dir == filepath.Join(root, "components", "runtime", u.cur.Runtime) ||
					dir == filepath.Join(root, "components", "tools", u.cur.Tools) {
					return u.failed("update manifest", fmt.Errorf("元件 %s 的識別碼與目前使用的版本衝突", comp.Name))
				}
			}
			if comp.Name == "models" {
				st.Models = comp.SHA256
				if installed(stagedModels(u.home), comp) {
					continue
				}
			}
			todo = append(todo, comp)
			offer.Size += comp.Size
		}
	}

	if !requested && !(mode == modeAuto && automatic && s.allowed(target)) {
		if s.Staged != nil {
			return nil
		}
		u.publish(func(st *UpdateStatus) { st.State, st.Offer = "available", offer })
		return nil
	}
	if err := u.download(ctx, src, st, todo, offer); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return err
	}
	s = loadUpdates(u.home)
	s.Staged, s.Wanted = st, ""
	if requested {
		s.Skipped = ""
	}
	if s.Notice != nil && s.Notice.Kind != "updated" {
		s.Notice = nil
	}
	if err := s.save(u.home); err != nil {
		return err
	}
	cleanUpdates(u.home, false)
	u.publish(func(st *UpdateStatus) { st.Step, st.Error = "", "" })
	u.sync(s)
	return nil
}

// runtimeFor keeps the installed kind of runtime, unless a different GPU runtime
// would not work on this machine and a CPU runtime is available.
func (u *Updater) runtimeFor(m *Manifest) (want, fallback string) {
	if !strings.HasPrefix(u.cur.Runtime, "cuda") {
		return runtimeCPU, ""
	}
	next, ok := m.find(runtimeCUDA)
	if !ok || next.ID == u.cur.Runtime {
		return runtimeCUDA, ""
	}
	if _, ok := m.find(runtimeCPU); !ok {
		return runtimeCUDA, ""
	}
	hw := Hardware{GPUs: u.gpus()}
	// Leaving the GPU runtime is lasting, so ask once more when the driver did not answer.
	if firstNvidia(hw).Driver == "" {
		hw.GPUs = u.gpus()
	}
	// Only lasting limits count; memory in use right now does not.
	if problem := gpuProblem(hw); problem != "" {
		return runtimeCPU, problem
	}
	return runtimeCUDA, ""
}

func (u *Updater) failed(where string, err error) error {
	if u.onFail != nil && !errors.Is(err, context.Canceled) && !strings.Contains(err.Error(), "無法連線") {
		u.onFail(where, err)
	}
	return err
}

func (u *Updater) download(ctx context.Context, src *Source, st *Staged, todo []Component, offer *Offer) error {
	root := storageRoot(u.home)
	updates := filepath.Join(root, "updates")
	if len(todo) > 0 {
		need := spaceNeeded(todo)
		if d := diskAt(root); d.Total > 0 && d.Free < need {
			u.publish(func(s *UpdateStatus) { s.Offer = offer })
			return fmt.Errorf("下載更新需要 %s，磁碟只剩 %s", gb(need), gb(d.Free))
		}
	}
	u.publish(func(s *UpdateStatus) {
		s.State, s.Offer, s.Done, s.Total, s.Error, s.Step = "downloading", offer, 0, offer.Size, "", ""
	})
	var base int64
	python := pythonPath(filepath.Join(root, "components", "runtime", st.Runtime))
	for _, c := range todo {
		dir := componentDir(root, stagedModels(u.home), c)
		cache := filepath.Join(updates, c.SHA256[:16])
		u.publish(func(s *UpdateStatus) { s.Step = "下載" + componentLabel(c.Name) })
		progress := func(n int64) {
			u.mu.Lock()
			u.status.Done = base + n
			if c.Compile && n == c.Size {
				u.status.Step = "準備" + componentLabel(c.Name)
			}
			due := time.Since(u.shown) > time.Second
			u.mu.Unlock()
			if due {
				u.publish(nil)
			}
		}
		staging := dir + ".staging"
		if err := src.stage(ctx, c, cache, staging, python, progress, &UI{}); err != nil {
			return u.failed("update download", err)
		}
		os.RemoveAll(dir)
		if err := replaceFile(staging, dir); err != nil {
			return err
		}
		os.RemoveAll(cache)
		base += c.Size
	}
	if st.Launcher != nil {
		u.publish(func(s *UpdateStatus) { s.Step = "下載啟動程式" })
		if err := src.fetchLauncher(ctx, u.home, *st.Launcher); err != nil {
			if st.LauncherOnly || ctx.Err() != nil {
				return err
			}
			u.failed("launcher download", err)
			st.Launcher = nil
		}
	}
	return nil
}
