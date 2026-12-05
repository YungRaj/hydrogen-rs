//! Microbenchmark comparing pure-Rust pipeline stages against Python parity baselines.

use hydrogen::economics::tea::{estimate_scenario_range, TEAOptions};
use hydrogen::fuel_cell::stack::{
    couple_reactor_to_pemfc_stack, CoupledReactorInput, CouplingOptions,
};
use hydrogen::reactors::equilibrium::equilibrium_ch4_conversion_tp;
use hydrogen::search::indexed_space::{candidate_at, total_size};
use hydrogen::stages::orchestration::run_full_campaign;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let total = total_size();
    let stride = (total / 100_000).max(1);

    // Warmup
    for i in 0..1000u64 {
        let _ = black_box(candidate_at((i * stride) % total));
    }

    // 1. Indexed Space: 100,000 candidate_at lookups
    let t0 = Instant::now();
    let mut count = 0usize;
    for i in 0..100_000u64 {
        let c = candidate_at((i * stride) % total).unwrap();
        count += black_box(c.len());
    }
    let dt_index_ms = t0.elapsed().as_secs_f64() * 1000.0;
    black_box(count);

    // 2. Equilibrium + TEA: 10,000 evaluations
    let t1 = Instant::now();
    let mut sum_cost = 0.0f64;
    for i in 0..10_000u64 {
        let temp = 873.15 + ((i % 40) as f64) * 10.0;
        let x = equilibrium_ch4_conversion_tp(temp, 101_325.0, 0.95).unwrap();
        let tea = estimate_scenario_range(x, TEAOptions::default()).unwrap();
        sum_cost += black_box(tea.min_usd_kg);
    }
    let dt_eq_tea_ms = t1.elapsed().as_secs_f64() * 1000.0;
    black_box(sum_cost);

    // 3. PEMFC 400-cell Stack Coupling: 1,000 evaluations
    let input = CoupledReactorInput {
        feedstock: Some("CH4".to_owned()),
        reactor_type: Some("PFR".to_owned()),
        champion_catalyst: Some("bench".to_owned()),
        catalyst_name: None,
        dft_calibrated_single_pass_ch4_conversion: None,
        single_pass_feedstock_conversion: Some(0.82),
        single_pass_ch4_conversion: Some(0.82),
        ch4_conversion: Some(0.82),
        h2_selectivity: Some(0.98),
        c2_carbon_selectivity: Some(0.02),
        solid_c_selectivity: Some(0.98),
        exit_x_h2: None,
        exit_x_co: None,
        exit_x_c2h4: None,
        t_k: Some(1073.15),
        specific_energy_kwh_kg_h2: None,
        dft_calibrated_energy_input_kwh_kg_h2_base: None,
        ergun_delta_p_bar: None,
        dft_calibrated_tea_base_h2_usd_kg: None,
        dft_calibrated_tea_optimistic_h2_usd_kg: None,
    };
    let t2 = Instant::now();
    let mut sum_lcoe = 0.0f64;
    for _ in 0..1_000u64 {
        let res = couple_reactor_to_pemfc_stack(&input, CouplingOptions::default()).unwrap();
        sum_lcoe += black_box(res.lcoe_total_usd_kwh_e);
    }
    let dt_stack_ms = t2.elapsed().as_secs_f64() * 1000.0;
    black_box(sum_lcoe);

    // 4. End-to-End 6-Phase Campaign (64 samples/class = 896 candidates, top-k = 10)
    let tmp = std::env::temp_dir().join("hydrogen_rs_bench_campaign");
    let _ = std::fs::remove_dir_all(&tmp);
    let t3 = Instant::now();
    let camp = run_full_campaign("production", &tmp, 64, 10).unwrap();
    let dt_campaign_ms = t3.elapsed().as_secs_f64() * 1000.0;
    black_box(camp.readiness.ready);
    let _ = std::fs::remove_dir_all(&tmp);

    println!(
        "{{\"indexed_space_100k_ms\":{dt_index_ms:.3},\"eq_tea_10k_ms\":{dt_eq_tea_ms:.3},\"stack_1k_ms\":{dt_stack_ms:.3},\"campaign_896_ms\":{dt_campaign_ms:.3}}}"
    );
}
