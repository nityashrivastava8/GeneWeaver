"""Textual terminal dashboard: progress, live GPU monitor, severity-ranked sites with red mismatches."""
import argparse

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.widgets import DataTable, Footer, Header, Label, ProgressBar, Static

from .gpu_monitor import GpuMonitor, format_gpu, gpu_count
from .parser import PAM_LEN, count_chunks, sequence_lengths
from .pipeline import scan, top_sites

SEV_STYLE = {"High": "bold red", "Medium": "bold yellow", "Low": "green"}


def site_text(site: str, guide: str) -> Text:
    """The site in guide orientation: mismatched bases in red, the PAM in magenta."""
    t = Text()
    for i, ch in enumerate(site[:len(guide)]):
        t.append(ch, style="bold red underline" if ch != guide[i] else "")
    t.append(site[len(guide):], style="bold magenta")
    return t


class GeneWeaverApp(App):
    TITLE = "GeneWeaver"
    CSS = """
    Screen { padding: 0 1; }
    ProgressBar { margin-bottom: 1; }
    #gpu { border: round $accent; padding: 0 1; height: auto; margin: 1 0; }
    #table { height: 1fr; min-height: 8; }
    #summary { margin-top: 1; }
    """
    BINDINGS = [("q", "quit", "Quit")]

    def __init__(self, fasta, guide, max_mm, chunk_size, backend, kernel, strands, workers):
        super().__init__()
        self.fasta, self.guide = fasta, guide.upper()
        self.max_mm, self.chunk_size = max_mm, chunk_size
        self.backend, self.kernel, self.strands, self.n_workers = backend, kernel, strands, workers

    def compose(self) -> ComposeResult:
        yield Header()
        yield Label("Chunks processed")
        yield ProgressBar(id="chunks", show_eta=True)
        yield Label("Base pairs scanned")
        yield ProgressBar(id="bp", show_eta=False)
        yield Static("Hits found: 0", id="hits")
        yield Static("", id="gpu")
        yield DataTable(id="table")
        yield Static("", id="summary")
        yield Footer()

    def on_mount(self) -> None:
        self.monitor = GpuMonitor()
        self.query_one("#gpu", Static).border_title = "GPU monitor"
        self.query_one("#table", DataTable).add_columns(
            "Severity", "Score", "Chrom", "Position", "Strand", "Mismatches", "Site (red = mismatch, magenta = PAM)")
        self.set_interval(1.0, self.refresh_gpu)
        self.refresh_gpu()
        self.run_scan()

    def refresh_gpu(self) -> None:
        self.query_one("#gpu", Static).update(format_gpu(self.monitor.snapshot()))

    def _totals(self, total_chunks, total_bp):
        self.query_one("#chunks", ProgressBar).update(total=total_chunks)
        self.query_one("#bp", ProgressBar).update(total=total_bp)

    def _progress(self, chunks, bp, hits):
        self.query_one("#chunks", ProgressBar).update(progress=chunks)
        self.query_one("#bp", ProgressBar).update(progress=bp)
        self.query_one("#hits", Static).update(f"Hits found: {hits:,}")

    def _finish(self, sites, stats, n_hits):
        table = self.query_one("#table", DataTable)
        table.clear()
        for r in sites:
            table.add_row(Text(r["severity"], style=SEV_STYLE[r["severity"]]), f"{r['score']:.3f}", r["chrom"],
                          f"{r['pos']:,}", r["strand"], str(r["mm"]), site_text(r["seq"], self.guide))
        self.query_one("#summary", Static).update(
            f"Done: {n_hits:,} sites in {stats['seconds']:.2f}s ({stats['bp_per_sec']/1e6:.1f} Mbp/s) | "
            f"backend {self.backend} | kernel {stats['kernel']} | strands {self.strands} | workers {self.n_workers}")

    def _fail(self, message):
        self.query_one("#summary", Static).update(f"[red]Error: {message}[/red]")

    @work(thread=True)
    def run_scan(self) -> None:
        # The scan runs in a worker thread so the interface never freezes.
        try:
            lengths = sequence_lengths(self.fasta)
            overlap = len(self.guide) + PAM_LEN - 1
            self.call_from_thread(self._totals, count_chunks(lengths, self.chunk_size, overlap), sum(lengths))
            cb = lambda c, b, h: self.call_from_thread(self._progress, c, b, h)
            if self.n_workers > 1:
                from .scaling import scan_distributed
                hits, stats = scan_distributed(self.fasta, self.guide, self.max_mm, self.chunk_size, self.backend,
                                               self.n_workers, self.strands, self.kernel, cb)
            else:
                hits, stats = scan(self.fasta, self.guide, self.max_mm, self.chunk_size, self.backend, cb,
                                   self.strands, self.kernel)
            sites = top_sites(self.fasta, hits, self.guide)
            self.call_from_thread(self._finish, sites, stats, len(hits))
        except Exception as exc:
            self.call_from_thread(self._fail, str(exc))


def main():
    p = argparse.ArgumentParser(description="GeneWeaver terminal dashboard")
    p.add_argument("fasta")
    p.add_argument("guide", help="guide sequence in DNA letters (20 is standard)")
    p.add_argument("--max-mismatches", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=4_000_000)
    p.add_argument("--backend", choices=["auto", "cpu", "gpu"], default="auto")
    p.add_argument("--kernel", choices=["shared", "global"], default="shared")
    p.add_argument("--strands", choices=["+", "-", "both"], default="both")
    p.add_argument("--workers", type=int, default=1, help="more than 1 uses Dask")
    a = p.parse_args()
    backend = a.backend if a.backend != "auto" else ("gpu" if gpu_count() else "cpu")
    GeneWeaverApp(a.fasta, a.guide, a.max_mismatches, a.chunk_size, backend, a.kernel, a.strands, a.workers).run()


if __name__ == "__main__":
    main()