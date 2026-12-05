//! Markdown & JSON report generation for Hydrogen pipeline campaigns.

use crate::stages::orchestration::PipelineStageSummary;
use std::fmt::Write as _;

/// Render a Markdown summary report for a single [`PipelineStageSummary`].
pub fn render_markdown_report(summary: &PipelineStageSummary) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Hydrogen Campaign Report");
    let _ = writeln!(out, "- **Candidate Index:** `{}`", summary.global_index);
    let _ = writeln!(out, "- **Material Class:** `{}`", summary.material_class);
    let _ = writeln!(out, "- **Mode:** `{}`", summary.mode);
    let _ = writeln!(out, "- **Feedstock:** `{}`", summary.feedstock);
    let _ = writeln!(out, "- **Temperature:** `{:.2} K`", summary.temperature_k);
    let _ = writeln!(out, "- **Equilibrium Conversion:** `{:.4}`", summary.equilibrium_conversion);
    let _ = writeln!(
        out,
        "- **TEA Cost Range:** `${:.3} - ${:.3} / kg H2`",
        summary.tea_range.min_usd_kg, summary.tea_range.max_usd_kg
    );
    out
}
