package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/llm"
)

// claudeCLIStub writes a fake `claude` executable that records the argv and the
// prompt it was given and answers with the canned envelope in $STUB_RESULT.
func claudeCLIStub(t *testing.T, result string) (argsPath, promptPath string) {
	t.Helper()
	dir := t.TempDir()
	resultPath := filepath.Join(dir, "result.json")
	if err := os.WriteFile(resultPath, []byte(result), 0o600); err != nil {
		t.Fatalf("write result: %v", err)
	}
	argsPath = filepath.Join(dir, "args.txt")
	promptPath = filepath.Join(dir, "prompt.txt")
	bin := filepath.Join(dir, "claude")
	script := "#!/bin/sh\n" +
		"printf '%s\\n' \"$@\" > " + argsPath + "\n" +
		"cat > " + promptPath + "\n" +
		"cat " + resultPath + "\n"
	if err := os.WriteFile(bin, []byte(script), 0o700); err != nil {
		t.Fatalf("write stub: %v", err)
	}
	t.Setenv("ARTEX_CLAUDE_BIN", bin)
	t.Setenv("ARTEX_CLAUDE_CONFIG_DIR", "")
	return argsPath, promptPath
}

const stubTurn = `{"is_error":false,"result":"{}","structured_output":` +
	`{"content":[{"type":"text","text":"checking the target"},{"type":"tool_use","id":"toolu_7","name":"http_request","input":{"method":"GET","url":"http://example.com"}}],"stop_reason":"tool_use"},` +
	`"usage":{"input_tokens":11,"output_tokens":22,"cache_read_input_tokens":3,"cache_creation_input_tokens":4}}`

func TestClaudeCLIComplete(t *testing.T) {
	argsPath, promptPath := claudeCLIStub(t, stubTurn)
	p := &claudeCLIProvider{cfg: Config{Format: FormatClaudeCLI, Model: "sonnet"}}
	req := llm.CompletionRequest{
		System:   []string{"You are an agent."},
		Tools:    []llm.ToolSchema{{Name: "http_request", Description: "d", InputSchema: map[string]any{"type": "object"}}},
		Messages: []llm.Message{llm.UserText("probe example.com")},
	}
	msg, stop, usage, err := p.Complete(context.Background(), req)
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if stop != "tool_use" {
		t.Errorf("stop reason = %q, want tool_use", stop)
	}
	if got := msg.Text(); got != "checking the target" {
		t.Errorf("text = %q", got)
	}
	tools := msg.ToolUses()
	if len(tools) != 1 || tools[0].Name != "http_request" || tools[0].ID != "toolu_7" {
		t.Fatalf("tool_use blocks = %+v", tools)
	}
	var input map[string]any
	if err := json.Unmarshal(tools[0].Input, &input); err != nil || input["method"] != "GET" {
		t.Errorf("tool input = %s (%v)", tools[0].Input, err)
	}
	want := llm.Usage{InputTokens: 11, OutputTokens: 22, CacheReadTokens: 3, CacheWriteTokens: 4}
	if usage != want {
		t.Errorf("usage = %+v, want %+v", usage, want)
	}
	// The turn must carry the tool schemas and the conversation as prompt
	// payload; the system prompt travels as the CLI's own --system-prompt.
	raw, err := os.ReadFile(promptPath)
	if err != nil {
		t.Fatalf("read prompt: %v", err)
	}
	prompt := string(raw)
	for _, want := range []string{"<artex_turn>", `"name":"http_request"`, "probe example.com"} {
		if !strings.Contains(prompt, want) {
			t.Errorf("prompt missing %q", want)
		}
	}
	if strings.Contains(prompt, "You are an agent.") {
		t.Error("system prompt must not be duplicated into the prompt payload")
	}
	argv, err := os.ReadFile(argsPath)
	if err != nil {
		t.Fatalf("read args: %v", err)
	}
	if !flagValue(string(argv), "--system-prompt", "You are an agent.") {
		t.Errorf("system prompt not passed via --system-prompt: %q", argv)
	}
}

// flagValue reports whether argv holds flag followed by value as two arguments.
func flagValue(argv, flag, value string) bool {
	args := strings.Split(strings.TrimRight(argv, "\n"), "\n")
	for i := 0; i+1 < len(args); i++ {
		if args[i] == flag && args[i+1] == value {
			return true
		}
	}
	return false
}

func TestClaudeCLIArgs(t *testing.T) {
	argsPath, _ := claudeCLIStub(t, stubTurn)
	p := &claudeCLIProvider{cfg: Config{Format: FormatClaudeCLI, Model: "sonnet", ReasoningEffort: "high"}}
	if _, _, _, err := p.Complete(context.Background(), llm.CompletionRequest{System: []string{"s"}}); err != nil {
		t.Fatalf("Complete: %v", err)
	}
	raw, err := os.ReadFile(argsPath)
	if err != nil {
		t.Fatalf("read args: %v", err)
	}
	args := strings.Split(strings.TrimRight(string(raw), "\n"), "\n")
	set := make(map[string]bool, len(args))
	for _, a := range args {
		set[a] = true
	}
	for _, want := range []string{"-p", "--output-format", "--json-schema", "--system-prompt", "--safe-mode", "--permission-prompts", "--no-session-persistence", "sonnet", "high"} {
		if !set[want] {
			t.Errorf("argv missing %q: %q", want, args)
		}
	}
	// No built-in tools: --tools must be followed by an empty value.
	tools := false
	for i := 0; i+1 < len(args); i++ {
		if args[i] == "--tools" && args[i+1] == "" {
			tools = true
		}
	}
	if !tools {
		t.Errorf("--tools is not set to the empty value: %q", args)
	}
}

func TestClaudeCLIStreamReplaysTurn(t *testing.T) {
	claudeCLIStub(t, stubTurn)
	p := &claudeCLIProvider{cfg: Config{Format: FormatClaudeCLI}}
	acc := llm.NewAccumulator()
	var events []llm.StreamEventType
	for ev, err := range p.Stream(context.Background(), llm.CompletionRequest{System: []string{"s"}}) {
		if err != nil {
			t.Fatalf("Stream: %v", err)
		}
		events = append(events, ev.Type)
		acc.Add(ev)
	}
	if len(events) < 5 {
		t.Fatalf("events = %v", events)
	}
	if events[0] != llm.SEMessageStart || events[len(events)-1] != llm.SEMessageStop {
		t.Errorf("stream bounds = %v", events)
	}
	msg := acc.Message()
	if got := msg.Text(); got != "checking the target" {
		t.Errorf("accumulated text = %q", got)
	}
	if len(msg.ToolUses()) != 1 {
		t.Errorf("accumulated tool_use = %+v", msg.Content)
	}
	if acc.StopReason != "tool_use" {
		t.Errorf("stop reason = %q", acc.StopReason)
	}
	want := llm.Usage{InputTokens: 11, OutputTokens: 22, CacheReadTokens: 3, CacheWriteTokens: 4}
	if acc.Usage != want {
		t.Errorf("accumulated usage = %+v, want %+v", acc.Usage, want)
	}
}

func TestClaudeCLIErrorEnvelope(t *testing.T) {
	claudeCLIStub(t, `{"is_error":true,"api_error":"no_credential","result":"Not logged in · Please run /login"}`)
	p := &claudeCLIProvider{cfg: Config{Format: FormatClaudeCLI}}
	_, _, _, err := p.Complete(context.Background(), llm.CompletionRequest{System: []string{"s"}})
	if err == nil || !strings.Contains(err.Error(), "Not logged in") {
		t.Fatalf("error = %v, want the login message", err)
	}
}

func TestClaudeCLIRejectsNonTurnOutput(t *testing.T) {
	claudeCLIStub(t, `{"is_error":false,"result":"hello"}`)
	p := &claudeCLIProvider{cfg: Config{Format: FormatClaudeCLI}}
	_, _, _, err := p.Complete(context.Background(), llm.CompletionRequest{System: []string{"s"}})
	if err == nil {
		t.Fatal("expected an error for a reply that is not a turn object")
	}
}

func TestClaudeCLIAssignsMissingToolIDs(t *testing.T) {
	claudeCLIStub(t, `{"is_error":false,"structured_output":{"content":[{"type":"tool_use","name":"scan","input":{"host":"x"}}],"stop_reason":"tool_use"}}`)
	p := &claudeCLIProvider{cfg: Config{Format: FormatClaudeCLI}}
	msg, stop, _, err := p.Complete(context.Background(), llm.CompletionRequest{System: []string{"s"}})
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	tools := msg.ToolUses()
	if len(tools) != 1 || !strings.HasPrefix(tools[0].ID, "toolu_") {
		t.Fatalf("tool_use = %+v", tools)
	}
	if stop != "tool_use" {
		t.Errorf("stop = %q", stop)
	}
}

func TestClaudeCLIDropsNamelessToolUse(t *testing.T) {
	claudeCLIStub(t, `{"is_error":false,"structured_output":{"content":[{"type":"tool_use","input":{"a":1}}],"stop_reason":"tool_use"}}`)
	p := &claudeCLIProvider{cfg: Config{Format: FormatClaudeCLI}}
	_, _, _, err := p.Complete(context.Background(), llm.CompletionRequest{System: []string{"s"}})
	if err == nil {
		t.Fatal("a tool_use without a name must not reach the harness")
	}
}

func TestFromEnvClaudeCLI(t *testing.T) {
	t.Setenv("ARTEX_LLM_PROVIDER", "claude-cli")
	t.Setenv("ARTEX_LLM_MODEL", "")
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "")
	cfg, ok := FromEnv()
	if !ok {
		t.Fatal("claude-cli must configure without any API key")
	}
	if cfg.Format != FormatClaudeCLI {
		t.Errorf("format = %q", cfg.Format)
	}
	if cfg.NeedsAPIKey() {
		t.Error("claude-cli must not require an API key")
	}
	if cfg.APIKey != "" || cfg.BaseURL != "" {
		t.Errorf("key/base URL must stay empty, got %q/%q", cfg.APIKey, cfg.BaseURL)
	}
	if p, err := cfg.NewProvider(); err != nil || p == nil {
		t.Fatalf("NewProvider: %v", err)
	}
	if got := cfg.Provider(); got != "claude-cli" {
		t.Errorf("Provider() = %q", got)
	}
}

func TestConfigFromClaudeCLI(t *testing.T) {
	c := ConfigFrom("claude-cli", "", "https://api.anthropic.com", "sk-should-not-stick", "http://proxy")
	if c.Format != FormatClaudeCLI || c.APIKey != "" || c.BaseURL != "" || c.Proxy != "" {
		t.Fatalf("config = %+v", c)
	}
	if c.NeedsAPIKey() {
		t.Error("claude-cli must not require an API key")
	}
}
