use pyo3::prelude::*;

#[pymodule]
mod rs_bpe {
    use pyo3::prelude::*;
    use std::collections::{HashMap, HashSet};

    type Pair = (u32, u32);

    fn add_pairs(
        counts: &mut HashMap<Pair, i64>,
        wheres: &mut HashMap<Pair, HashSet<usize>>,
        ids: &[u32],
        c: i64,
        idx: usize,
    ) {
        for w in ids.windows(2) {
            let p = (w[0], w[1]);
            *counts.entry(p).or_insert(0) += c;
            wheres.entry(p).or_default().insert(idx);
        }
    }

    fn remove_pairs(counts: &mut HashMap<Pair, i64>, ids: &[u32], c: i64) {
        for w in ids.windows(2) {
            let p = (w[0], w[1]);
            if let Some(v) = counts.get_mut(&p) {
                *v -= c;
                if *v <= 0 {
                    counts.remove(&p);
                }
            }
        }
    }

    fn merge_word(ids: &[u32], pair: Pair, new_id: u32) -> Option<Vec<u32>> {
        let mut out = Vec::with_capacity(ids.len());
        let mut i = 0;
        let mut changed = false;
        while i < ids.len() {
            if i + 1 < ids.len() && ids[i] == pair.0 && ids[i + 1] == pair.1 {
                out.push(new_id);
                i += 2;
                changed = true;
            } else {
                out.push(ids[i]);
                i += 1;
            }
        }
        changed.then_some(out)
    }

    #[pyfunction]
    fn train_bpe(
        words: Vec<(Vec<u32>, i64)>,
        num_merges: usize,
    ) -> (HashMap<u32, Vec<u8>>, Vec<(Vec<u8>, Vec<u8>)>) {
        let mut words = words;
        let mut vocab: Vec<Vec<u8>> = (0..256u32).map(|i| vec![i as u8]).collect();
        let mut merges: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

        let mut counts: HashMap<Pair, i64> = HashMap::new();
        let mut wheres: HashMap<Pair, HashSet<usize>> = HashMap::new();
        for (idx, (ids, c)) in words.iter().enumerate() {
            add_pairs(&mut counts, &mut wheres, ids, *c, idx);
        }

        for _ in 0..num_merges {
            let best = counts
                .iter()
                .max_by(|a, b| {
                    a.1.cmp(b.1).then_with(|| {
                        let ka = (&vocab[(a.0).0 as usize], &vocab[(a.0).1 as usize]);
                        let kb = (&vocab[(b.0).0 as usize], &vocab[(b.0).1 as usize]);
                        ka.cmp(&kb)
                    })
                })
                .map(|(&p, _)| p);
            let Some(pair) = best else { break };

            let new_id = vocab.len() as u32;
            let mut new_tok = vocab[pair.0 as usize].clone();
            new_tok.extend_from_slice(&vocab[pair.1 as usize]);
            merges.push((
                vocab[pair.0 as usize].clone(),
                vocab[pair.1 as usize].clone(),
            ));
            vocab.push(new_tok);

            let affected = wheres.remove(&pair).unwrap_or_default();
            for idx in affected {
                let c = words[idx].1;
                if let Some(new_ids) = merge_word(&words[idx].0, pair, new_id) {
                    remove_pairs(&mut counts, &words[idx].0, c);
                    add_pairs(&mut counts, &mut wheres, &new_ids, c, idx);
                    words[idx].0 = new_ids;
                }
            }
            counts.remove(&pair);
        }

        let vocab_map = vocab
            .into_iter()
            .enumerate()
            .map(|(i, b)| (i as u32, b))
            .collect();
        (vocab_map, merges)
    }
}
