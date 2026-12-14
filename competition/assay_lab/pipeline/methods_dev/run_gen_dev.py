"""GPU runner for the dev prompt test (PREREG_DEV.md): ../pilots/v2b/run_gen.py unchanged (imported read-only, the pattern of
../gateA_methods/run_gen_methods.py, which is not modified), with this test's three task names added to its MAX_NEW table at
16,384 new tokens (the Methods test's cap). Thinking on, temperature 0.6, top_p 0.95, top_k 20, one sample per record.
Usage as run_gen.py: python -u -I -B run_gen_dev.py --label L --out DIR --prompts F --seed S [--limit N]"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/pilots/v2b")
import run_gen as G  # noqa: E402

for _t in ("scope_direct", "scope_extract", "scope_bind"):
    G.MAX_NEW[_t] = 16384
if __name__ == "__main__":
    G.main()
