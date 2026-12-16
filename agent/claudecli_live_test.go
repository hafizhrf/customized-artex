package agent

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"
)

// TestClaudeCLILiveSmoke drives a real `claude` CLI turn (a connection test).
// It only runs when explicitly requested: ARTEX_CLAUDE_LIVE=1 go test ./agent/
// -run TestClaudeCLILiveSmoke -count=1
func TestClaudeCLILiveSmoke(t *testing.T) {
	if os.Getenv("ARTEX_CLAUDE_LIVE") != "1" {
		t.Skip("set ARTEX_CLAUDE_LIVE=1 to run against the installed claude CLI")
	}
	cfg := Config{Format: FormatClaudeCLI, Model: os.Getenv("ARTEX_LLM_MODEL"), Stream: true}
	lat, reply, err := TestConnection(context.Background(), cfg)
	if err != nil {
		t.Fatalf("TestConnection: %v", err)
	}
	if !strings.Contains(strings.ToUpper(reply), "OK") {
		t.Fatalf("reply = %q", reply)
	}
	t.Logf("claude-cli live test ok in %s: %q", lat.Round(time.Millisecond), reply)
}
