package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/Autumn-27/artex/db"
)

// A claude-cli profile is keyless end to end: it stores without an api_key,
// loads as the active config, passes the task chain's validation, joins the
// failover pool (the pool filter admits keyless formats by name) and its
// connection test completes against a stub `claude` executable — no key, no
// base URL, no HTTP request. Needs PostgreSQL (ARTEX_PG_DSN).
func TestClaudeCLIKeylessProfileLifecycle(t *testing.T) {
	skipWithoutDSN(t)
	m, err := NewManager(t.TempDir(), "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	if m.pg == nil {
		db.SkipNoPG(t)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	s := New(ctx, m, t.TempDir(), t.TempDir(), t.TempDir())

	// The stub `claude` answers one print-mode turn with a plain end_turn text.
	dir := t.TempDir()
	bin := filepath.Join(dir, "claude")
	envelope := `{"is_error":false,"result":"OK","structured_output":{"content":[{"type":"text","text":"OK"}],"stop_reason":"end_turn"},"usage":{"input_tokens":1,"output_tokens":1}}`
	script := "#!/bin/sh\ncat <<'JSON'\n" + envelope + "\nJSON\n"
	if err := os.WriteFile(bin, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("ARTEX_CLAUDE_BIN", bin)
	t.Setenv("ARTEX_CLAUDE_CONFIG_DIR", "")

	pid, err := m.pg.SaveProfile(&db.LLMProfile{
		Name: "claude-cli-local", Format: "claude-cli", Model: "",
		BaseURL: "", APIKey: "", IsDefault: true,
	})
	if err != nil {
		t.Fatalf("keyless claude-cli profile must save: %v", err)
	}
	t.Cleanup(func() { _, _ = m.pg.Exec("DELETE FROM llm_profiles WHERE id=$1", pid) })

	stored, err := m.pg.ProfileByID(pid)
	if err != nil || stored == nil {
		t.Fatalf("ProfileByID: %v %v", stored, err)
	}
	if stored.APIKey != "" {
		t.Fatalf("stored api_key = %q, want empty", stored.APIKey)
	}

	if _, ok := s.loadProfileConfig(pid); !ok {
		t.Fatal("keyless claude-cli profile must load")
	}
	if err := s.validateTaskProfileIDs([]int64{pid}); err != nil {
		t.Fatalf("task chain must accept keyless claude-cli: %v", err)
	}
	pool, err := m.pg.PoolProfiles()
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, p := range pool {
		if p.ID == pid {
			found = true
		}
	}
	if !found {
		t.Fatal("keyless claude-cli profile must join the failover pool")
	}

	// Connection test: no api_key, no base_url — the turn is a local CLI process.
	body, _ := json.Marshal(map[string]any{
		"profile_id": pid, "provider": "claude-cli", "model": "",
		"base_url": "", "api_key": "", "streaming": true,
	})
	req := httptest.NewRequest(http.MethodPost, "/api/llm/test", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	s.testLLM(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("handler status %d: %s", rec.Code, rec.Body.String())
	}
	var resp struct {
		OK    bool   `json:"ok"`
		Error string `json:"error"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &resp)
	if !resp.OK {
		t.Fatalf("connection test on keyless claude-cli failed: %s", resp.Error)
	}
}
