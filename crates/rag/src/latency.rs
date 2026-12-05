//! Latency: every configuration answers the same sample of questions, one question at a
//! time, in one session.
//!
//! Accuracy runs keep 4 questions in flight, so their latencies include queueing on the
//! local servers and are not reported. Here:
//! - one question at a time; for each question, every configuration answers it before the
//!   next question, in an order that rotates by one position per question, so a slow
//!   period of the executive's API (its speed varies with load and time of day) affects
//!   every configuration alike;
//! - each configuration is rebuilt from the `settings.json` of its accuracy run, and the run
//!   is refused if the current setup (models, prompts, embedding instruction, reranker
//!   file…) differs: the latency is measured on exactly the setup that was scored;
//! - one warm-up answer per configuration (not recorded) before timing;
//! - sample: every `every`-th of the 1,000 questions in MeMo's order, so both the tuning
//!   questions (1–300) and the held-out ones are covered.
//!
//! Output, in a new folder per session: `<config>/answers.jsonl` (answer records with their
//! latency breakdown in milliseconds) and `session.json`. A summary table is printed.

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use serde_json::{Value, json};
use sqlx::PgPool;

use crate::answers::{AnswerFile, Question, Record};
use crate::chat::Chat;
use crate::dataset::Dataset;
use crate::embed::Embedder;
use crate::rerank::Reranker;
use crate::retrieve::Index;
use crate::{simple, tuned};

/// How one configuration answers, rebuilt from its `settings.json`.
enum Method {
    Simple {
        index: Index,
        k: usize,
    },
    Tuned {
        index: Index,
        k: usize,
        candidates: usize,
        max_turns: u32,
        prompt: tuned::Prompt,
    },
}

struct Config {
    name: String,
    method: Method,
    /// The stored settings, checked against the current setup.
    settings: Value,
}

fn field<'a>(s: &'a Value, key: &str) -> Result<&'a Value> {
    s.get(key)
        .with_context(|| format!("settings.json has no {key:?}"))
}

fn usize_field(s: &Value, key: &str) -> Result<usize> {
    Ok(field(s, key)?
        .as_u64()
        .with_context(|| format!("{key} is not a number"))? as usize)
}

fn index_field(s: &Value) -> Result<Index> {
    let name = field(s, "index")?
        .as_str()
        .context("index is not a string")?;
    Index::from_str(name, true).map_err(|e| anyhow::anyhow!("unknown index {name:?}: {e}"))
}

fn load(folder: &Path) -> Result<Config> {
    let path = folder.join("settings.json");
    let settings: Value = serde_json::from_str(
        &fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?,
    )?;
    let name = field(&settings, "config")?
        .as_str()
        .context("config is not a string")?
        .to_owned();
    let dataset = Dataset::of_settings(&settings);
    ensure!(
        dataset == Dataset::Musique.name(),
        "{}: latency is measured on MuSiQue questions, this run is on {dataset}",
        path.display()
    );
    let method_name = field(&settings, "method")?.as_str().unwrap_or_default();
    let method = if method_name.starts_with("simple RAG") {
        Method::Simple {
            index: index_field(&settings)?,
            k: usize_field(&settings, "k")?,
        }
    } else if method_name.starts_with("tuned RAG") {
        Method::Tuned {
            index: index_field(&settings)?,
            k: usize_field(&settings, "k_per_turn")?,
            candidates: usize_field(&settings, "candidates")?,
            max_turns: usize_field(&settings, "max_turns")? as u32,
            prompt: match settings.get("prompt").and_then(Value::as_str) {
                None => tuned::Prompt::Standard,
                Some("evidence chain") => tuned::Prompt::Evidence,
                Some(other) => bail!("{}: unknown prompt {other:?}", path.display()),
            },
        }
    } else {
        bail!(
            "{}: no latency runner for method {method_name:?}",
            path.display()
        )
    };
    Ok(Config {
        name,
        method,
        settings,
    })
}

/// Shared clients and the current setup every configuration is checked against.
pub struct Env<'a> {
    pub pool: &'a PgPool,
    pub embedder: &'a Embedder,
    pub reranker: &'a Reranker,
    pub chat: &'a Chat,
    pub instruction: &'a str,
    pub reranker_file: &'a str,
}

impl Config {
    /// Checks that the current setup reproduces the stored settings, then answers `q` if
    /// given (`None`: check only).
    async fn run(&self, env: &Env<'_>, out: &Path, q: Option<&Question>) -> Result<Option<Record>> {
        let n = usize_field(&self.settings, "subset_size")?;
        let (now, record) = match self.method {
            Method::Simple { index, k } => {
                let opts = simple::Options {
                    index,
                    k,
                    config: &self.name,
                    concurrency: 1,
                    instruction: env.instruction,
                    results_dir: out,
                };
                let now = simple::settings(&opts, env.chat, env.embedder, n);
                let rec = match q {
                    Some(q) => {
                        Some(simple::answer_one(env.pool, env.embedder, env.chat, q, &opts).await?)
                    }
                    None => None,
                };
                (now, rec)
            }
            Method::Tuned {
                index,
                k,
                candidates,
                max_turns,
                prompt,
            } => {
                let opts = tuned::Options {
                    dataset: Dataset::Musique,
                    config: &self.name,
                    k,
                    candidates,
                    max_turns,
                    prompt,
                    index,
                    concurrency: 1,
                    instruction: env.instruction,
                    results_dir: out,
                };
                let cx = tuned::Ctx {
                    pool: env.pool,
                    embedder: env.embedder,
                    reranker: env.reranker,
                    chat: env.chat,
                    opts: &opts,
                };
                let now = tuned::settings(&cx, n, env.reranker_file);
                let rec = match q {
                    Some(q) => Some(tuned::answer_one(&cx, q).await?),
                    None => None,
                };
                (now, rec)
            }
        };
        ensure!(
            now == self.settings,
            "{}: the current setup differs from the accuracy run's settings.json\nstored: {}\nnow:    {now}",
            self.name,
            self.settings
        );
        Ok(record)
    }
}

/// The configurations answering question `j`, in rotated order.
fn rotation(m: usize, j: usize) -> impl Iterator<Item = usize> {
    (0..m).map(move |i| (i + j) % m)
}

/// Nearest-rank percentile of sorted values.
fn percentile(sorted: &[u64], p: f64) -> u64 {
    let rank = ((p * sorted.len() as f64).ceil() as usize).max(1);
    sorted[rank - 1]
}

#[derive(Default)]
struct Stats {
    total: Vec<u64>,
    embed: Vec<u64>,
    retrieve: Vec<u64>,
    rerank: Vec<u64>,
    llm: Vec<u64>,
    calls: Vec<u64>,
    input_tokens: Vec<u64>,
}

impl Stats {
    fn add(&mut self, r: &Record) {
        let l = &r.latency_ms;
        self.total.push(l.total);
        for (v, x) in [
            (&mut self.embed, l.embed),
            (&mut self.retrieve, l.retrieve),
            (&mut self.rerank, l.rerank),
            (&mut self.llm, l.llm),
        ] {
            if let Some(x) = x {
                v.push(x);
            }
        }
        self.calls.push(r.llm_calls as u64);
        self.input_tokens.push(r.input_tokens);
    }

    fn row(&mut self, name: &str) -> String {
        let med = |v: &mut Vec<u64>| -> String {
            if v.is_empty() {
                return "–".into();
            }
            v.sort_unstable();
            percentile(v, 0.5).to_string()
        };
        let mean = |v: &[u64]| v.iter().sum::<u64>() as f64 / v.len().max(1) as f64;
        self.total.sort_unstable();
        format!(
            "| {name} | {} | {} | {} | {} | {} | {} | {} | {:.2} | {:.0} |",
            self.total.len(),
            percentile(&self.total, 0.5),
            percentile(&self.total, 0.9),
            med(&mut self.embed),
            med(&mut self.retrieve),
            med(&mut self.rerank),
            med(&mut self.llm),
            mean(&self.calls),
            mean(&self.input_tokens),
        )
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub struct Options<'a> {
    pub folders: &'a [std::path::PathBuf],
    pub n: usize,
    pub every: usize,
    pub out: &'a Path,
}

pub async fn run(env: &Env<'_>, data_dir: &Path, opts: Options<'_>) -> Result<()> {
    ensure!(
        !opts.out.exists(),
        "{} exists: a latency session is one sitting, use a new folder",
        opts.out.display()
    );
    let configs = opts
        .folders
        .iter()
        .map(|f| load(f))
        .collect::<Result<Vec<_>>>()?;
    for c in &configs {
        c.run(env, opts.out, None).await?;
    }

    let answerable: Vec<Question> = crate::answers::expected(data_dir, Dataset::Musique, 1000)?
        .0
        .into_iter()
        .take(1000)
        .collect();
    ensure!(
        opts.every >= 2,
        "--every must be at least 2 (the warm-up question is outside the sample)"
    );
    let sample: Vec<&Question> = answerable.iter().step_by(opts.every).take(opts.n).collect();
    let warm_up = &answerable[1];

    fs::create_dir_all(opts.out)?;
    let mut session = json!({
        "method": "one question at a time; per question every configuration answers, order rotated by one each question; one warm-up answer per configuration first",
        "configs": configs.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
        "sample": format!("every {}th of the 1,000 questions (MeMo's order), first {}", opts.every, sample.len()),
        "qids": sample.iter().map(|q| q.qid.as_str()).collect::<Vec<_>>(),
        "warm_up_qid": warm_up.qid,
        "executive_model": env.chat.model(),
        "started_unix": unix_now(),
    });
    let session_path = opts.out.join("session.json");
    fs::write(
        &session_path,
        serde_json::to_string_pretty(&session)? + "\n",
    )?;

    println!("warm-up: {} configurations", configs.len());
    for c in &configs {
        c.run(env, opts.out, Some(warm_up)).await?;
    }

    let mut files = configs
        .iter()
        .map(|c| AnswerFile::open(opts.out, &c.name))
        .collect::<Result<Vec<_>>>()?;
    let mut stats: Vec<Stats> = configs.iter().map(|_| Stats::default()).collect();
    for (j, q) in sample.iter().enumerate() {
        for i in rotation(configs.len(), j) {
            let rec = configs[i]
                .run(env, opts.out, Some(q))
                .await?
                .context("no record")?;
            stats[i].add(&rec);
            files[i].write(&rec)?;
        }
        println!("  {}/{}", j + 1, sample.len());
    }

    session["finished_unix"] = json!(unix_now());
    fs::write(
        &session_path,
        serde_json::to_string_pretty(&session)? + "\n",
    )?;

    println!(
        "\nLatency, ms (one question at a time, {} questions; components: medians)\n",
        sample.len()
    );
    println!(
        "| config | n | total median | total p90 | embed | retrieve | rerank | LLM | LLM calls / q | input tokens / q |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for (c, s) in configs.iter().zip(&mut stats) {
        println!("{}", s.row(&c.name));
    }
    println!("\nwritten: {}", opts.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_starts_one_later_each_question() {
        let orders: Vec<Vec<usize>> = (0..4).map(|j| rotation(3, j).collect()).collect();
        assert_eq!(orders, [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 1, 2]]);
    }

    #[test]
    fn nearest_rank_percentiles() {
        let v: Vec<u64> = (1..=10).collect();
        assert_eq!(percentile(&v, 0.5), 5);
        assert_eq!(percentile(&v, 0.9), 9);
        assert_eq!(percentile(&[7], 0.9), 7);
    }

    #[test]
    fn settings_files_of_both_methods_load() {
        let dir = std::env::temp_dir().join(format!("latency-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("settings.json"),
            r#"{"config":"x","method":"tuned RAG: …","index":"full","k_per_turn":9,"candidates":20,"max_turns":3,"prompt":"evidence chain"}"#,
        )
        .unwrap();
        let c = load(&dir).unwrap();
        assert!(matches!(
            c.method,
            Method::Tuned {
                index: Index::Full,
                k: 9,
                candidates: 20,
                max_turns: 3,
                prompt: tuned::Prompt::Evidence
            }
        ));
        fs::write(
            dir.join("settings.json"),
            r#"{"config":"y","method":"simple RAG (MeMo paper baseline)","index":"paper-dedup","k":9}"#,
        )
        .unwrap();
        assert!(matches!(
            load(&dir).unwrap().method,
            Method::Simple {
                index: Index::PaperDedup,
                k: 9
            }
        ));
        fs::write(
            dir.join("settings.json"),
            r#"{"config":"z","method":"MeMo"}"#,
        )
        .unwrap();
        assert!(load(&dir).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }
}
