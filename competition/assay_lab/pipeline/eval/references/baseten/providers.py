"""Provider and model table for the open-weight reference panel (Claude, 2026-12-05). Stdlib only; imported locally by the driver
and shipped (this one file) into the Modal transport image.

A provider row says where the OpenAI-compatible endpoint is, how the key is sent, which Modal secret / env var holds the key, which
ledger file it uses and its hard stop. A Nebius arm can be added later by adding a MODELS row; no new code.

Prices are integer nanodollars per token (USD per million tokens x 1000):
  Baseten, baseten.co/pricing checked 2026-12-05 (`date`: Sat Dec 5 2026, ~12:10 PST):
    gpt-oss-120b      in $0.10/M,                 out $0.50/M   (no cached-input price listed)
    DeepSeek V4 Pro   in $1.32/M, cached $0.132/M, out $3.96/M
    Nemotron 3 Ultra  in $0.60/M, cached $0.12/M,  out $2.40/M
  The LEDGER charges every prompt token at the full input price (cached discount ignored: conservative, so the hard stop can only
  trip early, never late). The listed cached price is kept for the descriptive "list-price" estimate only.
Reasoning (docs.baseten.co/development/model-apis/reasoning, read 2026-12-05): top-level `reasoning_effort`; gpt-oss default "medium"
  (values none..max), DeepSeek V4 Pro on by default (none/low/high/max), Nemotron 3 Ultra OFF by default ("high" turns it on).
  Reasoning comes back in message.reasoning_content; max_tokens caps the whole completion, reasoning included; reasoning is billed as
  completion tokens. The panel sends reasoning_effort "high" to all three.
"""

PROVIDERS = {
    "baseten": {
        "base_url": "https://inference.baseten.co/v1",
        "auth_header": "Authorization", "auth_prefix": "Api-Key ",
        "modal_secret": "baseten-api-key", "env_var": "BASETEN_API_KEY",
        "ledger": "ledger_baseten.sqlite",
        "hard_stop_usd": 70.00,          # whole panel, smoke included (the smoke itself runs under SMOKE_STOP_USD)
    },
    "nebius": {  # defined for a possible later arm; NOT approved and never called by this lane
        "base_url": "https://api.tokenfactory.nebius.com/v1",
        "auth_header": "Authorization", "auth_prefix": "Bearer ",
        "modal_secret": "nebius-assay", "env_var": "NEBIUS_API_KEY",
        "ledger": "ledger_nebius.sqlite",
        "hard_stop_usd": 0.00,           # 0 = refuse every request until the user approves an amount
    },
}

SMOKE_STOP_USD = 3.00

# key -> provider, model id, prices (nd/token: input, cached input or None, output), request settings
MODELS = {
    "gpt-oss-120b": {
        "provider": "baseten", "id": "openai/gpt-oss-120b", "price_nd": (100, None, 500),
        "request": {"reasoning_effort": "high"},
    },
    "deepseek-v4-pro": {
        "provider": "baseten", "id": "deepseek-ai/DeepSeek-V4-Pro-0813", "price_nd": (1320, 132, 3960),
        "request": {"reasoning_effort": "high"},
    },
    "nemotron-3-ultra": {
        "provider": "baseten", "id": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B", "price_nd": (600, 120, 2400),
        "request": {"reasoning_effort": "high"},
    },
    "qwen3.8-27b-nebius": {  # optional same-family reference on GH-I only: NOT approved (needs the user's go-ahead and a terms check)
        "provider": "nebius", "id": "Qwen/Qwen3.8-27B", "price_nd": None,
        "request": {}, "approved": False,
    },
}

PANEL = ("gpt-oss-120b", "deepseek-v4-pro", "nemotron-3-ultra")

# Decoding fixed for every panel request (see PREREG_BASETEN_PANEL_DRAFT.md). Whether each is honoured is measured in the smoke.
DECODING = {"temperature": 0, "cap_param": "max_tokens", "cap": 16384, "seed": True}  # smoke ran 8,192; raised from its evidence (PREREG section 3)


def model(key):
    m = MODELS[key]
    if m.get("approved") is False:
        raise SystemExit(f"{key}: not approved (needs the user's go-ahead and a terms check)")
    return m
