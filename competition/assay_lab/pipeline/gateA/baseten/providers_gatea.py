"""Provider and model table for Gate A's frontier arm (adapted copy of assay_lab/eval/references/baseten/providers.py; that file is not
modified). Stdlib only; shipped (this one file) into the Modal transport image.

Prices (integer nanodollars per token = USD per million tokens x 1000), from the reference panel's table (baseten.co/pricing, checked
Sat Dec 5 2026 ~12:10 PST; the coordinator should re-check before launch):
  DeepSeek V4 Pro   in $1.32/M, cached $0.132/M, out $3.96/M
  Nemotron 3 Ultra  in $0.60/M, cached $0.12/M,  out $2.40/M
The ledger charges every prompt token at the full input price (conservative). Reasoning: top-level reasoning_effort "high" (Nemotron's
reasoning is OFF by default; "high" turns it on); max_tokens caps the whole completion, reasoning included.
Gate A's own ledger file and hard stop: nothing is shared with the reference panel's ledger."""

PROVIDERS = {
    "baseten": {
        "base_url": "https://inference.baseten.co/v1",
        "auth_header": "Authorization", "auth_prefix": "Api-Key ",
        "modal_secret": "baseten-api-key", "env_var": "BASETEN_API_KEY",
        "ledger": "ledger_gatea_baseten.sqlite",
        "hard_stop_usd": 60.00,          # Gate A frontier arm, both phases (the launch passes a lower --stop-usd)
    },
}

MODELS = {
    "deepseek-v4-pro": {
        "provider": "baseten", "id": "deepseek-ai/DeepSeek-V4-Pro-0813", "price_nd": (1320, 132, 3960),
        "request": {"reasoning_effort": "high"},
    },
    "nemotron-3-ultra": {
        "provider": "baseten", "id": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B", "price_nd": (600, 120, 2400),
        "request": {"reasoning_effort": "high"},
    },
}

# Same decoding as the reference panel (temperature 0 with a per-prompt seed; provider sampling is not reproducible), cap 16,384 =
# the Qwen3-8B arm's cap, so both arms have the same completion budget.
DECODING = {"temperature": 0, "cap_param": "max_tokens", "cap": 16384, "seed": True}
