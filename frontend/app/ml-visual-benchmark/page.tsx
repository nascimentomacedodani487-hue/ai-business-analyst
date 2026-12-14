
import Link from "next/link";
import PlotlyBenchmark from "@/components/visualization/plotly-benchmark";

export default function MLVisualBenchmarkPage() {
  return (
    <>
      <header className="border-b border-white/[0.07] bg-[#0d0f15]">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-5 py-4 md:px-8">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-blue-400">
              AI Business Analyst
            </p>
            <p className="mt-1 text-xs text-zinc-500">
              Ambiente isolado de validação gráfica
            </p>
          </div>

          <Link
            href="/ml"
            className="rounded-lg border border-white/10 px-3 py-2 text-xs text-zinc-400 transition hover:bg-white/[0.05] hover:text-zinc-200"
          >
            ← Voltar para ML Experiments
          </Link>
        </div>
      </header>

      <PlotlyBenchmark />
    </>
  );
}
