"""Textual dashboard scaffold (Week 2). GPU stats panel is a placeholder."""
import argparse

from textual import work
from textual.app import App, ComposeResult
from textual.widgets import Footer, Header, Label, ProgressBar, Static

from .parser import PAM_LEN, count_chunks, sequence_lengths
from .pipeline import scan


class GeneWeaverApp(App):
    TITLE = "GeneWeaver"
    CSS = """
    Screen { padding: 1 2; }
    ProgressBar { margin-bottom: 1; }
    #gpu { border: round $accent; padding: 1; height: auto; margin-top: 1; }
    #summary { margin-top: 1; }
    """
    BINDINGS = [("q", "quit", "Quit")]

    def __init__(self, fasta, guide, max_mm, chunk_size, backend):
        super().__init__()
        self.fasta, self.guide = fasta, guide
        self.max_mm, self.chunk_size, self.backend = max_mm, chunk_size, backend

    def compose(self) -> ComposeResult:
        yield Header()
        yield Label("Chunks processed")
        yield ProgressBar(id="chunks", show_eta=True)
        yield Label("Base pairs scanned")
        yield ProgressBar(id="bp", show_eta=False)
        yield Static("Hits found: 0", id="hits")
        yield Static("GPU monitor (memory / utilisation): coming in Week 3", id="gpu")
        yield Static("", id="summary")
        yield Footer()

    def on_mount(self) -> None:
        self.run_scan()

    def _update(self, chunks, bp, hits):
        self.query_one("#chunks", ProgressBar).update(progress=chunks)
        self.query_one("#bp", ProgressBar).update(progress=bp)
        self.query_one("#hits", Static).update(f"Hits found: {hits}")

    def _set_totals(self, total_chunks, total_bp):
        self.query_one("#chunks", ProgressBar).update(total=total_chunks)
        self.query_one("#bp", ProgressBar).update(total=total_bp)

    def _finish(self, hits, stats):
        top = sorted(hits, key=lambda h: h.mismatches)[:10]
        lines = [f"Done in {stats['seconds']:.2f}s ({stats['bp_per_sec']/1e6:.2f} Mbp/s)"]
        lines += [f"  {h.chrom}:{h.pos}  mismatches={h.mismatches}" for h in top]
        self.query_one("#summary", Static).update("\n".join(lines))

    @work(thread=True)
    def run_scan(self) -> None:
        # Alignment runs in a worker thread so the UI never freezes.
        lengths = sequence_lengths(self.fasta)
        overlap = len(self.guide) + PAM_LEN - 1
        self.call_from_thread(
            self._set_totals, count_chunks(lengths, self.chunk_size, overlap), sum(lengths)
        )
        hits, stats = scan(
            self.fasta, self.guide, self.max_mm, self.chunk_size, self.backend,
            on_progress=lambda c, b, h: self.call_from_thread(self._update, c, b, h),
        )
        self.call_from_thread(self._finish, hits, stats)


def main():
    p = argparse.ArgumentParser(description="GeneWeaver dashboard")
    p.add_argument("fasta")
    p.add_argument("guide", help="20-bp guide RNA sequence (DNA letters)")
    p.add_argument("--max-mismatches", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=1_000_000)
    p.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    a = p.parse_args()
    GeneWeaverApp(a.fasta, a.guide, a.max_mismatches, a.chunk_size, a.backend).run()


if __name__ == "__main__":
    main()