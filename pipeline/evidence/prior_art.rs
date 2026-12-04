//! Prior-art novelty comparison against known literature catalysts.

pub fn is_novel_against_prior_art(candidate_key: &str, prior_art_keys: &[&str]) -> bool {
    !prior_art_keys.contains(&candidate_key)
}
