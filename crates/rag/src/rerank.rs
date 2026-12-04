//! Client for a reranking endpoint (llama.cpp `llama-server --reranking`, see
//! scripts/serve_reranker.sh): a cross-encoder scores each (question, passage) pair.

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::retrieve::Hit;

#[derive(Clone)]
pub struct Reranker {
    http: reqwest::Client,
    base_url: String,
    model: String,
}

#[derive(Deserialize)]
struct Response {
    results: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    index: usize,
    relevance_score: f32,
}

impl Reranker {
    /// From RERANKER_BASE_URL and RERANKER_MODEL.
    pub fn from_env() -> Result<Self> {
        let var =
            |k: &str| std::env::var(k).with_context(|| format!("{k} not set (see .env.example)"));
        Ok(Self {
            http: reqwest::Client::new(),
            base_url: var("RERANKER_BASE_URL")?.trim_end_matches('/').to_owned(),
            model: var("RERANKER_MODEL")?,
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// One relevance score per document, in input order (raw logits: higher = more relevant).
    pub async fn scores(&self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        if documents.is_empty() {
            return Ok(vec![]);
        }
        let resp = self
            .http
            .post(format!("{}/rerank", self.base_url))
            .json(&json!({"model": self.model, "query": query, "documents": documents}))
            .send()
            .await
            .with_context(|| format!("reranker unreachable at {}", self.base_url))?;
        if !resp.status().is_success() {
            bail!(
                "reranker: {} {}",
                resp.status(),
                resp.text().await.unwrap_or_default()
            );
        }
        let results = resp.json::<Response>().await?.results;
        ensure!(
            results.len() == documents.len(),
            "asked {} scores, got {}",
            documents.len(),
            results.len()
        );
        let mut out = vec![f32::NAN; documents.len()];
        for r in results {
            out[r.index] = r.relevance_score;
        }
        ensure!(
            out.iter().all(|s| !s.is_nan()),
            "reranker skipped some documents"
        );
        Ok(out)
    }

    /// The hits reordered by relevance to the question (best first), with their scores.
    pub async fn rerank(&self, question: &str, hits: Vec<Hit>) -> Result<Vec<(Hit, f32)>> {
        let docs: Vec<String> = hits.iter().map(Hit::title_and_text).collect();
        let scores = self.scores(question, &docs).await?;
        let mut scored: Vec<(Hit, f32)> = hits.into_iter().zip(scores).collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.id.cmp(&b.0.id)));
        Ok(scored)
    }

    /// GGUF file and llama.cpp build actually served, recorded with each run.
    pub async fn server_info(&self) -> Result<(String, String)> {
        let root = self.base_url.trim_end_matches("/v1");
        let props: Value = self
            .http
            .get(format!("{root}/props"))
            .send()
            .await?
            .json()
            .await?;
        let path = props["model_path"].as_str().unwrap_or("unknown");
        Ok((
            path.rsplit('/').next().unwrap_or(path).to_owned(),
            props["build_info"].as_str().unwrap_or("unknown").to_owned(),
        ))
    }
}
