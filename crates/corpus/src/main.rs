//! Build the corpus and the question mappings.
//!
//! Inputs (in `--data-dir`):
//! - `raw/musique/musique_ans_v1.0_dev.jsonl`: MuSiQue-Ans dev set (scripts/download_musique.sh).
//!   Each question comes with ~20 Wikipedia paragraphs: its supporting paragraphs + distractors.
//! - `subsets/msq1000_question_ids.txt`: the 1,000 questions used by the MeMo paper.
//! - `subsets/musique_negative_N_doc_ids_per_query.json`: for each question, the hard-negative
//!   distractors MeMo adds to its training data (N = number of hops).
//!
//! The same paragraph is often attached to several questions; it is stored once, under a
//! stable content-derived ID (see `lib.rs`).
//!
//! Outputs (in `--data-dir`):
//! - `corpus.jsonl`: one line per unique paragraph `{id, title, text, in_memory}`, sorted by
//!   id. `in_memory` marks the paragraphs MeMo trains on (supporting + hard negatives);
//!   the others are the remaining distractors.
//! - `questions.jsonl`: one line per question, in MeMo's order:
//!   `{qid, question, answer, answer_aliases, supporting (hop order), negatives}`.
//! - `memo_id_map.json`: MeMo's paragraph IDs → our IDs. MeMo names a paragraph by its
//!   position in a question (`<qid>_para<idx>_chunk0`), so one paragraph has several MeMo IDs.
//! - `paper_index.jsonl`: the index the MeMo paper's RAG baselines searched, one entry per
//!   (question, supporting or hard-negative position) `{entry_id, passage_id}`. Paragraphs
//!   shared by several questions appear several times, as in their index.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use corpus::{normalise, stable_id};
use serde::{Deserialize, Serialize};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "data")]
    data_dir: PathBuf,
}

#[derive(Deserialize)]
struct Record {
    id: String,
    question: String,
    answer: String,
    answer_aliases: Vec<String>,
    paragraphs: Vec<Paragraph>,
    question_decomposition: Vec<Step>,
}

#[derive(Deserialize)]
struct Paragraph {
    idx: usize,
    title: String,
    paragraph_text: String,
    is_supporting: bool,
}

#[derive(Deserialize)]
struct Step {
    paragraph_support_idx: Option<usize>,
}

#[derive(Serialize)]
struct Passage {
    id: String,
    title: String,
    text: String,
    in_memory: bool,
}

#[derive(Serialize)]
struct Question<'a> {
    qid: &'a str,
    question: &'a str,
    answer: &'a str,
    answer_aliases: &'a [String],
    supporting: Vec<String>,
    negatives: Vec<String>,
}

fn memo_docid(qid: &str, idx: usize) -> String {
    format!("{qid}_para{idx}_chunk0")
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dir = &args.data_dir;

    let qids: Vec<String> = fs::read_to_string(dir.join("subsets/msq1000_question_ids.txt"))?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(str::to_owned)
        .collect();
    let negatives: HashMap<String, Vec<String>> = serde_json::from_str(&fs::read_to_string(
        dir.join("subsets/musique_negative_N_doc_ids_per_query.json"),
    )?)?;
    let wanted: HashSet<&str> = qids.iter().map(String::as_str).collect();
    ensure!(
        qids.len() == wanted.len(),
        "duplicate question ids in subset"
    );

    let mut records: HashMap<String, Record> = HashMap::new();
    let raw = dir.join("raw/musique/musique_ans_v1.0_dev.jsonl");
    for line in
        BufReader::new(File::open(&raw).with_context(|| format!("open {}", raw.display()))?).lines()
    {
        let r: Record = serde_json::from_str(&line?)?;
        if wanted.contains(r.id.as_str()) {
            records.insert(r.id.clone(), r);
        }
    }
    ensure!(
        records.len() == qids.len(),
        "only {} of {} subset ids found in dev",
        records.len(),
        qids.len()
    );

    // Deduplicate by (title, normalised text); the first occurrence, in question order, wins.
    let mut passages: Vec<Passage> = Vec::new();
    let mut by_key: HashMap<(String, String), usize> = HashMap::new();
    let mut id_owner: HashMap<String, (String, String)> = HashMap::new();
    let mut memo_map: BTreeMap<String, String> = BTreeMap::new();
    let mut paper_index: BTreeMap<String, String> = BTreeMap::new();
    let mut questions = Vec::with_capacity(qids.len());

    for qid in &qids {
        let r = &records[qid];
        let neg_ids: HashSet<&str> = negatives
            .get(qid)
            .with_context(|| format!("{qid}: no negatives entry"))?
            .iter()
            .map(String::as_str)
            .collect();
        let mut para_id: HashMap<usize, String> = HashMap::new();

        for p in &r.paragraphs {
            let key = (p.title.clone(), normalise(&p.paragraph_text));
            let memo = memo_docid(qid, p.idx);
            let in_memory = p.is_supporting || neg_ids.contains(memo.as_str());
            let i = match by_key.get(&key) {
                Some(&i) => i,
                None => {
                    let id = stable_id(&p.title, &p.paragraph_text);
                    if let Some(other) = id_owner.insert(id.clone(), key.clone()) {
                        bail!("id collision on {id}: {:?} vs {:?}", other.0, key.0);
                    }
                    passages.push(Passage {
                        id,
                        title: p.title.clone(),
                        text: p.paragraph_text.clone(),
                        in_memory: false,
                    });
                    by_key.insert(key, passages.len() - 1);
                    passages.len() - 1
                }
            };
            passages[i].in_memory |= in_memory;
            para_id.insert(p.idx, passages[i].id.clone());
            if in_memory {
                paper_index.insert(memo.clone(), passages[i].id.clone());
            }
            memo_map.insert(memo, passages[i].id.clone());
        }

        // Supporting paragraphs in hop order; must match the is_supporting flags.
        let supporting: Vec<String> = r
            .question_decomposition
            .iter()
            .map(|s| {
                s.paragraph_support_idx
                    .with_context(|| format!("{qid}: hop without paragraph"))
            })
            .map(|idx| Ok(para_id[&idx?].clone()))
            .collect::<Result<_>>()?;
        let flagged: HashSet<&String> = r
            .paragraphs
            .iter()
            .filter(|p| p.is_supporting)
            .map(|p| &para_id[&p.idx])
            .collect();
        ensure!(
            supporting.iter().collect::<HashSet<_>>() == flagged,
            "{qid}: decomposition and is_supporting disagree"
        );

        let negs = negatives[qid]
            .iter()
            .map(|m| {
                memo_map
                    .get(m)
                    .cloned()
                    .with_context(|| format!("{qid}: unknown negative {m}"))
            })
            .collect::<Result<_>>()?;

        questions.push(Question {
            qid,
            question: &r.question,
            answer: &r.answer,
            answer_aliases: &r.answer_aliases,
            supporting,
            negatives: negs,
        });
    }

    passages.sort_by(|a, b| a.id.cmp(&b.id));

    let mut w = BufWriter::new(File::create(dir.join("corpus.jsonl"))?);
    for p in &passages {
        serde_json::to_writer(&mut w, p)?;
        w.write_all(b"\n")?;
    }
    w.flush()?;

    let mut w = BufWriter::new(File::create(dir.join("questions.jsonl"))?);
    for q in &questions {
        serde_json::to_writer(&mut w, q)?;
        w.write_all(b"\n")?;
    }
    w.flush()?;

    let mut w = BufWriter::new(File::create(dir.join("memo_id_map.json"))?);
    serde_json::to_writer_pretty(&mut w, &memo_map)?;
    w.write_all(b"\n")?;
    w.flush()?;

    let mut w = BufWriter::new(File::create(dir.join("paper_index.jsonl"))?);
    for (entry_id, passage_id) in &paper_index {
        serde_json::to_writer(
            &mut w,
            &serde_json::json!({"entry_id": entry_id, "passage_id": passage_id}),
        )?;
        w.write_all(b"\n")?;
    }
    w.flush()?;

    let in_memory = passages.iter().filter(|p| p.in_memory).count();
    let supporting: HashSet<&String> = questions.iter().flat_map(|q| &q.supporting).collect();
    let raw_paragraphs: usize = records.values().map(|r| r.paragraphs.len()).sum();
    println!("questions          {}", questions.len());
    println!("raw paragraphs     {raw_paragraphs}");
    println!("full corpus        {}", passages.len());
    println!("memory corpus      {in_memory}");
    println!("supporting (uniq)  {}", supporting.len());
    println!("memo ids mapped    {}", memo_map.len());
    println!("paper index        {} entries", paper_index.len());
    Ok(())
}
