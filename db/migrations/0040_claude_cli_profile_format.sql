-- Keyless claude-cli format: every model call runs as a local `claude` CLI
-- process authenticated by its own login, so the profile stores no api_key.
-- schema.sql already carries the current format list, but 0014 re-asserted the
-- old list after it on a fresh database; re-assert the current one here so a
-- first boot accepts a claude-cli profile without a second restart.
ALTER TABLE llm_profiles DROP CONSTRAINT IF EXISTS llm_profiles_format_check;
ALTER TABLE llm_profiles ADD CONSTRAINT llm_profiles_format_check
    CHECK (format IN ('openai','anthropic','openai-responses','ollama','bedrock-gateway','claude-cli'));
