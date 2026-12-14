"""SCALE-1 teacher provider table (adapted copy of ../../gateA/baseten/providers_gatea.py; that file is not modified). Stdlib only;
shipped (this one file) into the Modal transport image.

Nebius Token Factory, OpenAI-compatible. Price (integer nanodollars per token = USD per million tokens x 1000) from the Token
Factory catalog read on Dec 4 (partners/NEBIUS_CAPABILITY.md): Nemotron 3 Ultra in $1.00/M, out $3.00/M (no cached price used:
every prompt token is charged at the full input price, conservative). The model id and the reasoning request come from the S0
probe (PLAN_SCALE1.md section 3) and are filled in below before S1; S0 itself sends only probe calls.
SCALE-1's own ledger file and hard stop ($90 over S0-S2): nothing is shared with Gate A's or the panel's ledgers."""

PROVIDERS = {
    "nebius": {
        "base_url": "https://api.tokenfactory.nebius.com/v1",
        "auth_header": "Authorization", "auth_prefix": "Bearer ",
        "modal_secret": "nebius-assay", "env_var": "NEBIUS_API_KEY",
        "ledger": "ledger_scale1_nebius.sqlite",
        "hard_stop_usd": 90.00,
    },
}

MODELS = {
    "nemotron-3-ultra-nebius": {
        "provider": "nebius", "id": "nvidia/Nemotron-3-Ultra-550b-a55b", "price_nd": (1000, None, 3000),   # id from S0 (Dec 8 19:07)
        "request": {"reasoning_effort": "high"},   # S0: returns reasoning_content (49 reasoning tokens on the probe), as on Baseten
    },
}

# Same decoding as the Baseten teacher run (corpus2_pool run2 meta): temperature 0, a per-prompt seed, cap 16,384.
DECODING = {"temperature": 0, "cap_param": "max_tokens", "cap": 16384, "seed": True}
