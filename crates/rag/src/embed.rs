//! Client for an OpenAI-compatible embedding endpoint (llama.cpp `llama-server --embedding`,
//! see scripts/serve_embedding.sh).

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

/// How a passage is embedded for our RAG configurations.
pub fn passage_text(title: &str, text: &str) -> String {
    format!("{title}\n{text}")
}

/// How a question is embedded. Qwen3-Embedding is instruction-aware: queries get a task
/// instruction, passages none. Format from the model card.
pub fn query_text(instruction: &str, question: &str) -> String {
    format!("Instruct: {instruction}\nQuery:{question}")
}

#[derive(Clone)]
pub struct Embedder {
    http: reqwest::Client,
    base_url: String,
    model: String,
}

#[derive(Deserialize)]
struct Response {
    data: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    index: usize,
    embedding: Vec<f32>,
}

impl Embedder {
    pub fn new(base_url: &str, model: &str) -> Self {
        Self {
            http: reqwest::Client::new(),
            base_url: base_url.trim_end_matches('/').to_owned(),
            model: model.to_owned(),
        }
    }

    pub fn from_env() -> Result<Self> {
        let base_url = std::env::var("EMBEDDING_BASE_URL").context("EMBEDDING_BASE_URL not set")?;
        let model = std::env::var("EMBEDDING_MODEL").context("EMBEDDING_MODEL not set")?;
        Ok(Self::new(&base_url, &model))
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// Embeddings in input order (L2-normalised by the server).
    pub async fn embed(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>> {
        let resp = self
            .http
            .post(format!("{}/embeddings", self.base_url))
            .json(&json!({"model": self.model, "input": inputs}))
            .send()
            .await
            .with_context(|| format!("embedding server unreachable at {}", self.base_url))?;
        if !resp.status().is_success() {
            bail!(
                "embedding server: {} {}",
                resp.status(),
                resp.text().await.unwrap_or_default()
            );
        }
        let mut data = resp.json::<Response>().await?.data;
        ensure!(
            data.len() == inputs.len(),
            "asked {} embeddings, got {}",
            inputs.len(),
            data.len()
        );
        data.sort_by_key(|d| d.index);
        Ok(data.into_iter().map(|d| d.embedding).collect())
    }

    /// What the server is actually running: GGUF file name and llama.cpp build.
    /// Recorded in index_meta so an index can always be traced to its model.
    pub async fn server_info(&self) -> Result<(String, String)> {
        let root = self.base_url.trim_end_matches("/v1");
        let props: Value = self
            .http
            .get(format!("{root}/props"))
            .send()
            .await
            .with_context(|| format!("embedding server unreachable at {root}"))?
            .json()
            .await?;
        let path = props["model_path"].as_str().unwrap_or("unknown");
        let file = path.rsplit('/').next().unwrap_or(path).to_owned();
        let build = props["build_info"].as_str().unwrap_or("unknown").to_owned();
        Ok((file, build))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        assert_eq!(
            passage_text("FC Barcelona", "Founded in 1899."),
            "FC Barcelona\nFounded in 1899."
        );
        assert_eq!(
            query_text("Retrieve passages", "Who founded it?"),
            "Instruct: Retrieve passages\nQuery:Who founded it?"
        );
    }
}
