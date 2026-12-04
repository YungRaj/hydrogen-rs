//! Final report generation stage.

use crate::data_models::stages::ReportState;
use crate::evidence::report_generator::render_markdown_report;
use crate::stages::orchestration::PipelineStageSummary;
use std::path::Path;

pub fn run_report_stage(
    report_path: &Path,
    summary: &PipelineStageSummary,
) -> std::io::Result<ReportState> {
    if let Some(parent) = report_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let md = render_markdown_report(summary);
    std::fs::write(report_path, md)?;
    Ok(ReportState {
        report_path: report_path.display().to_string(),
    })
}
