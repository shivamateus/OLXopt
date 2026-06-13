"""OLXopt command-line interface (typer)."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="OLXopt — multimodal deal finder for OLX.pt", no_args_is_help=True)
db_app = typer.Typer(help="Database management")
app.add_typer(db_app, name="db")
console = Console()


@db_app.command("init")
def db_init() -> None:
    """Create the pgvector extension, tables and ANN indexes."""
    from olxopt.db.session import init_db

    init_db()
    console.print("[green]Database initialised.[/green]")


@db_app.command("reset")
def db_reset(
    yes: bool = typer.Option(False, "--yes", help="Skip confirmation."),
) -> None:
    """Drop and recreate all tables (destructive)."""
    if not yes:
        typer.confirm("This drops ALL data. Continue?", abort=True)
    from olxopt.db.session import drop_all, init_db

    drop_all()
    init_db()
    console.print("[yellow]Database reset.[/yellow]")


@app.command()
def ingest(
    category: str = typer.Option("eletronica", "--category", "-c"),
    max_items: int = typer.Option(200, "--max", "-m"),
) -> None:
    """Fetch listings (API or scraper) into the database."""
    from olxopt.pipeline.ingest import ingest_olx

    stats = ingest_olx(category=category, max_items=max_items)
    console.print(
        f"[green]Ingest done[/green] fetched={stats.fetched} "
        f"created={stats.created} updated={stats.updated} unchanged={stats.unchanged}"
    )


@app.command()
def embed(
    rebuild: bool = typer.Option(False, "--rebuild", help="Re-embed all listings."),
) -> None:
    """Compute image + text + fused embeddings (requires the `ml` extra)."""
    from olxopt.pipeline.embed import embed_listings

    stats = embed_listings(rebuild=rebuild)
    console.print(f"[green]Embedded[/green] listings={stats.embedded} fused={stats.fused}")


@app.command()
def train(rounds: int = typer.Option(300, "--rounds")) -> None:
    """Train the LightGBM quantile price model."""
    from olxopt.pipeline.score import train_price_model

    report = train_price_model(num_boost_round=rounds)
    console.print(
        f"[green]Trained[/green] n={report.n_train} "
        f"MAE(log)={report.mae_log:.3f} P10–P90 coverage={report.coverage_80:.1%}"
    )


@app.command()
def score(
    run: bool = typer.Option(True, "--run/--no-run", help="Recompute before showing."),
    show: int = typer.Option(20, "--show", "-n"),
) -> None:
    """Score listings into opportunities and print the top deals."""
    from olxopt.db.session import session_scope
    from olxopt.pipeline.score import score_listings, top_opportunities

    if run:
        n = score_listings()
        console.print(f"[green]Scored[/green] {n} listings.")

    with session_scope() as session:
        rows = top_opportunities(session, limit=show)
        _print_opportunities(rows)


@app.command()
def search(query: str, limit: int = typer.Option(20, "--limit", "-n")) -> None:
    """Semantic search over listings (requires the `ml` extra)."""
    from olxopt.db.session import session_scope
    from olxopt.search.semantic import semantic_search

    with session_scope() as session:
        hits = semantic_search(session, query, limit=limit)
        table = Table(title=f"Semantic results for: {query}")
        table.add_column("dist", justify="right")
        table.add_column("price", justify="right")
        table.add_column("title")
        for h in hits:
            price = f"€{h.price:,.0f}" if h.price is not None else "—"
            table.add_row(f"{h.distance:.3f}", price, h.title[:70])
        console.print(table)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Run the FastAPI read API (requires the `api` extra)."""
    import uvicorn

    uvicorn.run("olxopt.api.main:app", host=host, port=port, reload=False)


def _print_opportunities(rows) -> None:
    table = Table(title="Top underpriced opportunities")
    table.add_column("score", justify="right")
    table.add_column("asking", justify="right")
    table.add_column("fair (P10–P50–P90)", justify="right")
    table.add_column("why")
    table.add_column("title")
    for opp, listing in rows:
        fair = f"€{opp.predicted_p10:,.0f}–{opp.predicted_p50:,.0f}–{opp.predicted_p90:,.0f}"
        why = []
        reasons = opp.reasons or {}
        if reasons.get("below_p10"):
            why.append("below P10")
        if reasons.get("under_marketed"):
            why.append("under-marketed")
        disc = reasons.get("discount_pct")
        if disc:
            why.append(f"{disc:.0%} off")
        table.add_row(
            f"{opp.score:.2f}",
            f"€{float(opp.asking):,.0f}",
            fair,
            ", ".join(why) or "—",
            (listing.title or "")[:60],
        )
    console.print(table)


if __name__ == "__main__":
    app()
