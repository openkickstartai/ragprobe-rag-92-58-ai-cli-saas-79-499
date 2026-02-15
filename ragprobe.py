#!/usr/bin/env python3
"""RAGProbe CLI — RAG retrieval quality regression detection."""
import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from engine import evaluate_suite, compare_results, load_config

console = Console()

SAMPLE_CONFIG = """# RAGProbe golden test suite — version control this file
k: 5
test_cases:
  - query: "How to reset my password"
    relevant: ["doc-auth-01", "doc-auth-02"]
    retrieved: ["doc-auth-01", "doc-faq-03", "doc-auth-02", "doc-misc-01", "doc-pricing-01"]
  - query: "Pricing plans comparison"
    relevant: ["doc-pricing-01"]
    retrieved: ["doc-pricing-01", "doc-pricing-02", "doc-faq-01", "doc-auth-01", "doc-misc-02"]
  - query: "API rate limits"
    relevant: ["doc-api-01", "doc-api-02", "doc-api-03"]
    retrieved: ["doc-api-01", "doc-misc-01", "doc-api-03", "doc-faq-02", "doc-api-02"]
  - query: "How to configure SSO"
    relevant: ["doc-sso-01", "doc-sso-02"]
    retrieved: ["doc-sso-01", "doc-sso-02", "doc-auth-01", "doc-misc-03", "doc-faq-05"]
"""


@click.group()
@click.version_option("0.1.0", prog_name="ragprobe")
def cli():
    """RAGProbe — Catch RAG retrieval regressions before your users do."""


@cli.command()
@click.option("-o", "--output", default="ragprobe.yaml", help="Output config path")
def init(output):
    """Generate a sample golden test suite config."""
    path = Path(output)
    if path.exists():
        if not click.confirm(f"{output} exists. Overwrite?"):
            return
    path.write_text(SAMPLE_CONFIG)
    console.print(f"[green]✓[/green] Created [bold]{output}[/bold] — edit with your golden queries")


@cli.command()
@click.option("-c", "--config", default="ragprobe.yaml", help="Test suite config")
@click.option("--save-baseline", type=str, default=None, help="Save results as baseline JSON")
@click.option("--json-output", is_flag=True, help="Output raw JSON instead of table")
def bench(config, save_baseline, json_output):
    """Run retrieval quality benchmark on your golden test suite."""
    cfg = load_config(config)
    results = evaluate_suite(cfg["test_cases"], cfg.get("k", 5))
    if json_output:
        click.echo(json.dumps(results, indent=2))
    else:
        tbl = Table(title=f"RAGProbe Benchmark  (n={results['n_queries']}, k={results['k']})")
        for m in ["recall", "precision", "mrr", "ndcg"]:
            label = "MRR" if m == "mrr" else f"{m.upper()}@{results['k']}"
            tbl.add_column(label, justify="center", style="cyan")
        a = results["aggregate"]
        tbl.add_row(*[f"{a[m]:.4f}" for m in ["recall", "precision", "mrr", "ndcg"]])
        console.print(tbl)
    if save_baseline:
        Path(save_baseline).write_text(json.dumps(results, indent=2))
        console.print(f"[green]✓[/green] Baseline saved to [bold]{save_baseline}[/bold]")


@cli.command()
@click.option("-c", "--config", default="ragprobe.yaml", help="Test suite config")
@click.option("-b", "--baseline", required=True, help="Baseline JSON file")
@click.option("--min-recall", type=float, default=None, help="Absolute minimum recall")
@click.option("--min-mrr", type=float, default=None, help="Absolute minimum MRR")
@click.option("--threshold", type=float, default=0.02, help="Regression delta threshold")
def gate(config, baseline, min_recall, min_mrr, threshold):
    """CI/CD quality gate — exits 1 on retrieval regression."""
    cfg = load_config(config)
    current = evaluate_suite(cfg["test_cases"], cfg.get("k", 5))
    base = json.loads(Path(baseline).read_text())
    report = compare_results(current, base, threshold=threshold)
    failed = report["regressions_detected"]
    console.print("\n[bold]RAGProbe Quality Gate[/bold]\n")
    for m, d in report["metrics"].items():
        if d["regressed"]:
            icon = "[red]✗ ↓"
        elif d["delta"] > 0:
            icon = "[green]✓ ↑"
        else:
            icon = "[dim]= ─"
        console.print(f"  {icon}[/] {m.upper():>10}: {d['baseline']:.4f} → {d['current']:.4f}  ({d['pct_change']:+.1f}%)")
    if min_recall and current["aggregate"]["recall"] < min_recall:
        failed = True
        console.print(f"\n  [red]✗[/] Recall {current['aggregate']['recall']:.4f} below minimum {min_recall}")
    if min_mrr and current["aggregate"]["mrr"] < min_mrr:
        failed = True
        console.print(f"  [red]✗[/] MRR {current['aggregate']['mrr']:.4f} below minimum {min_mrr}")
    if failed:
        console.print("\n[red bold]✗ QUALITY GATE FAILED — retrieval regression detected[/]")
        sys.exit(1)
    console.print("\n[green bold]✓ All quality gates passed[/]")


if __name__ == "__main__":
    cli()
