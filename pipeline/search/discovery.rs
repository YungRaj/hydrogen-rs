//! Pareto non-dominated sorting and discovery utilities.

/// Partition minimization objectives into Pareto fronts (best to worst).
pub fn fast_non_dominated_sort(objectives: &[Vec<f64>]) -> Vec<Vec<usize>> {
    let mut remaining: Vec<usize> = (0..objectives.len()).collect();
    let mut fronts: Vec<Vec<usize>> = Vec::new();

    while !remaining.is_empty() {
        let m = remaining.len();
        let mut efficient = vec![true; m];

        for i in 0..m {
            if !efficient[i] {
                continue;
            }
            let row_i = &objectives[remaining[i]];
            for j in 0..m {
                if i == j || !efficient[j] {
                    continue;
                }
                let row_j = &objectives[remaining[j]];
                let le_all = row_i.iter().zip(row_j).all(|(&a, &b)| a <= b);
                let lt_any = row_i.iter().zip(row_j).any(|(&a, &b)| a < b);
                if le_all && lt_any {
                    efficient[j] = false;
                }
            }
        }

        let mut front = Vec::new();
        let mut next_remaining = Vec::new();
        for (pos, &orig_idx) in remaining.iter().enumerate() {
            if efficient[pos] {
                front.push(orig_idx);
            } else {
                next_remaining.push(orig_idx);
            }
        }
        fronts.push(front);
        remaining = next_remaining;
    }

    fronts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pareto_fronts_ordering() {
        let obj = vec![
            vec![1.0, 2.0],
            vec![2.0, 1.0],
            vec![3.0, 3.0],
            vec![1.5, 1.5],
        ];
        let fronts = fast_non_dominated_sort(&obj);
        assert_eq!(fronts, vec![vec![0, 1, 3], vec![2]]);
    }
}
