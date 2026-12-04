//! Client for the executive LLM: any OpenAI-compatible chat endpoint (DeepSeek's API here).

use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

const MAX_ATTEMPTS: u32 = 6;

#[derive(Clone)]
pub struct Chat {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    thinking: Option<String>,
}

pub struct Reply {
    pub content: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

#[derive(Deserialize)]
struct Response {
    choices: Vec<Choice>,
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

#[derive(Deserialize)]
struct Message {
    content: Option<String>,
}

#[derive(Deserialize)]
struct Usage {
    prompt_tokens: u64,
    completion_tokens: u64,
}

/// The first complete JSON object in a model reply, from its first `{`. Text before it
/// (a preamble, a code fence) and after it (a stray brace, a second object, a comment) is
/// ignored: one malformed tail should not lose an otherwise valid reply. `None` if no
/// complete object of type `T` starts there.
pub fn first_json<T: DeserializeOwned>(text: &str) -> Option<T> {
    let start = text.find('{')?;
    serde_json::Deserializer::from_str(&text[start..])
        .into_iter::<T>()
        .next()?
        .ok()
}

impl Chat {
    /// From EXECUTIVE_BASE_URL, EXECUTIVE_API_KEY, EXECUTIVE_MODEL and EXECUTIVE_THINKING
    /// (`enabled` / `disabled`, sent as DeepSeek's `thinking` parameter; unset = not sent).
    pub fn from_env() -> Result<Self> {
        let var =
            |k: &str| std::env::var(k).with_context(|| format!("{k} not set (see .env.example)"));
        Ok(Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(240))
                .build()?,
            base_url: var("EXECUTIVE_BASE_URL")?.trim_end_matches('/').to_owned(),
            api_key: var("EXECUTIVE_API_KEY")?,
            model: var("EXECUTIVE_MODEL")?,
            thinking: match std::env::var("EXECUTIVE_THINKING")
                .ok()
                .filter(|v| !v.is_empty())
            {
                Some(v) if v == "enabled" || v == "disabled" => Some(v),
                Some(v) => bail!("EXECUTIVE_THINKING must be 'enabled' or 'disabled', not {v:?}"),
                None => None,
            },
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// The reasoning setting sent with every request (recorded with each run).
    pub fn thinking(&self) -> &str {
        self.thinking.as_deref().unwrap_or("provider default")
    }

    /// One chat completion. Retries rate limits, server errors and connection failures
    /// with exponential backoff; other errors (bad request, auth) fail at once.
    pub async fn complete(
        &self,
        messages: &[Value],
        temperature: f64,
        max_tokens: u32,
    ) -> Result<Reply> {
        self.request(messages, temperature, max_tokens, false).await
    }

    /// Same, constrained to return a JSON object (OpenAI-style `response_format`; the
    /// prompt must mention JSON).
    pub async fn complete_json(
        &self,
        messages: &[Value],
        temperature: f64,
        max_tokens: u32,
    ) -> Result<Reply> {
        self.request(messages, temperature, max_tokens, true).await
    }

    async fn request(
        &self,
        messages: &[Value],
        temperature: f64,
        max_tokens: u32,
        json_mode: bool,
    ) -> Result<Reply> {
        let mut body = json!({
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        });
        // Reasoning models spend hidden tokens before answering, and those count toward
        // max_tokens: with thinking on, long contexts can exhaust the budget before any
        // answer is written.
        if let Some(t) = &self.thinking {
            body["thinking"] = json!({"type": t});
        }
        if json_mode {
            body["response_format"] = json!({"type": "json_object"});
        }
        let mut last_err = String::new();
        for attempt in 0..MAX_ATTEMPTS {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_secs(2u64.pow(attempt).min(60))).await;
            }
            let resp = match self
                .http
                .post(format!("{}/chat/completions", self.base_url))
                .bearer_auth(&self.api_key)
                .json(&body)
                .send()
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    last_err = e.to_string();
                    continue;
                }
            };
            let status = resp.status();
            if status.is_success() {
                let r: Response = resp.json().await.context("unexpected chat response")?;
                let content = r
                    .choices
                    .into_iter()
                    .next()
                    .and_then(|c| c.message.content)
                    .unwrap_or_default();
                let (i, o) = r
                    .usage
                    .map_or((0, 0), |u| (u.prompt_tokens, u.completion_tokens));
                return Ok(Reply {
                    content,
                    input_tokens: i,
                    output_tokens: o,
                });
            }
            last_err = format!("{status} {}", resp.text().await.unwrap_or_default());
            if status.as_u16() != 429 && !status.is_server_error() {
                bail!("executive: {last_err}");
            }
        }
        bail!("executive failed after {MAX_ATTEMPTS} attempts: {last_err}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_json_recovers_a_valid_object_with_noise_around_it() {
        let parse = |t: &str| first_json::<Value>(t);
        // A real output: the object was closed early, then a stray field followed.
        let v =
            parse(r#"{"action": "search", "query": "USB current"}, "explanation": "x"}"#).unwrap();
        assert_eq!(
            (v["action"].as_str(), v["query"].as_str()),
            (Some("search"), Some("USB current"))
        );
        assert_eq!(parse("```json\n{\"a\": 1}\n```").unwrap()["a"], 1);
        assert_eq!(parse(r#"Sure: {"a": "}{"} {"b": 2}"#).unwrap()["a"], "}{");
        assert!(parse("no json here").is_none());
        assert!(parse(r#"{"a": 1"#).is_none()); // truncated
        assert!(first_json::<Vec<u8>>(r#"{"a": 1}"#).is_none()); // wrong shape
    }
}
