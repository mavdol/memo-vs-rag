//! The benchmark a command works on: where its files and results live.
//!
//! - MuSiQue: `<data-dir>/` (corpus, questions, 50 unanswerable questions), `results/<config>/`.
//! - NarrativeQA: `<data-dir>/narrativeqa/` (no unanswerable set), `results/narrativeqa/<config>/`.
//!
//! Settings that differ per dataset are read from `NARRATIVEQA_<name>` for NarrativeQA
//! (`env_var`): the database (`DATABASE_URL`) and the embedding query instruction, which
//! describes the dataset's task. Each dataset has its own database: `rag index` deletes
//! the passages its corpus lacks, so one database cannot hold two corpora. The database
//! records which dataset it holds, and every command checks it (`index.rs`).

use std::path::{Path, PathBuf};

use clap::ValueEnum;
use serde_json::Value;

#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum)]
pub enum Dataset {
    Musique,
    Narrativeqa,
}

impl Dataset {
    pub fn name(self) -> &'static str {
        match self {
            Dataset::Musique => "musique",
            Dataset::Narrativeqa => "narrativeqa",
        }
    }

    /// The environment variable holding this dataset's value of a per-dataset setting.
    pub fn env_var(self, name: &str) -> String {
        match self {
            Dataset::Musique => name.to_owned(),
            Dataset::Narrativeqa => format!("NARRATIVEQA_{name}"),
        }
    }

    /// The dataset's files under `--data-dir`.
    pub fn data_dir(self, root: &Path) -> PathBuf {
        match self {
            Dataset::Musique => root.to_path_buf(),
            Dataset::Narrativeqa => root.join("narrativeqa"),
        }
    }

    /// The dataset's results under RESULTS_DIR.
    pub fn results_dir(self, root: &Path) -> PathBuf {
        match self {
            Dataset::Musique => root.to_path_buf(),
            Dataset::Narrativeqa => root.join("narrativeqa"),
        }
    }

    /// Questions whose evidence is only partly in the corpus (expected answer: abstain).
    pub fn unanswerable_file(self) -> Option<&'static str> {
        match self {
            Dataset::Musique => Some("subsets/unanswerable_50.jsonl"),
            Dataset::Narrativeqa => None,
        }
    }

    /// MeMo trains one memory per dataset. The served file must be this dataset's memory
    /// (`scripts/serve_memory.sh`, `MEMORY_GGUF`): its name starts with this prefix.
    pub fn memo_memory_prefix(self) -> &'static str {
        match self {
            Dataset::Musique => "memo-official-",
            Dataset::Narrativeqa => "memo-nqa-",
        }
    }

    /// Records the dataset in a run's settings. MuSiQue runs predate this key and keep their
    /// settings unchanged, so they can still be resumed and re-timed.
    pub fn tag(self, settings: &mut Value) {
        if self != Dataset::Musique {
            settings["dataset"] = self.name().into();
        }
    }

    /// The dataset a run's settings belong to.
    pub fn of_settings(settings: &Value) -> &str {
        settings["dataset"].as_str().unwrap_or("musique")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn musique_keeps_its_paths_and_settings() {
        let (data, results) = (Path::new("data"), Path::new("results"));
        assert_eq!(Dataset::Musique.data_dir(data), data);
        assert_eq!(Dataset::Musique.results_dir(results), results);
        assert_eq!(
            Dataset::Narrativeqa.data_dir(data),
            Path::new("data/narrativeqa")
        );
        assert_eq!(
            Dataset::Narrativeqa.results_dir(results),
            Path::new("results/narrativeqa")
        );

        let mut settings = json!({"k": 9});
        Dataset::Musique.tag(&mut settings);
        assert_eq!(settings, json!({"k": 9}));
        assert_eq!(Dataset::of_settings(&settings), "musique");
        Dataset::Narrativeqa.tag(&mut settings);
        assert_eq!(Dataset::of_settings(&settings), "narrativeqa");

        assert!("memo-official-bf16.gguf".starts_with(Dataset::Musique.memo_memory_prefix()));
        assert!(!"memo-official-bf16.gguf".starts_with(Dataset::Narrativeqa.memo_memory_prefix()));
        assert!(!"memo-nqa-bf16.gguf".starts_with(Dataset::Musique.memo_memory_prefix()));

        assert_eq!(Dataset::Musique.env_var("DATABASE_URL"), "DATABASE_URL");
        assert_eq!(
            Dataset::Narrativeqa.env_var("DATABASE_URL"),
            "NARRATIVEQA_DATABASE_URL"
        );
    }
}
