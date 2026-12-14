"""Read the workspace usage meter on Modal CPU. Print only counts and USD micros."""
import modal

app = modal.App("assay-whitecircle-usage")


def get_usage():
    import json
    import os
    from urllib.error import HTTPError
    from urllib.request import HTTPRedirectHandler, Request, build_opener

    region = os.environ["WHITECIRCLE_REGION"].strip().lower()
    if region not in {"us", "eu"}:
        raise ValueError("WHITECIRCLE_REGION must be us or eu")
    key = os.environ["WHITECIRCLE_API_KEY"].strip().strip("\"'").removeprefix("Bearer ").strip()
    prefix = next((p for p in ("wceu-", "wcus-", "wc-") if key.startswith(p)), "")
    key_region = "eu" if key.startswith("wceu-") else "us" if key.startswith(("wcus-","wc-")) else None
    host_region = key_region or region
    headers = {
        "Authorization": "Bearer " + key,
        "whitecircle-version": "2026-06-01",
        "Accept": "application/json",
    }
    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = build_opener(NoRedirect())
    def request(path):
        req = Request(f"https://{host_region}.whitecircle.com/api/"+path, headers=headers)
        return opener.open(req, timeout=20)

    def reason(error):
        try:
            body = json.load(error)
        except (UnicodeError, ValueError):
            return "unrecognized response"
        message = str(body).lower()
        for phrase in ("missing or invalid authorization header", "expired", "revoked",
                       "invalid api key", "api key not found", "invalid token", "unauthorized",
                       "insufficient permissions", "invalid key", "not authenticated"):
            if phrase in message:
                return phrase
        return "unrecognized response"

    masked = any(marker in key for marker in ("...", "…", "•", "*", "<", ">"))
    if masked or not key.isascii() or any(c.isspace() for c in key):
        return {"credential_format": "contains masking, placeholder, whitespace, or non-ASCII characters"}
    suffix = key[len(prefix):]
    if suffix.lower().startswith(("wcus-", "wc-", "wceu-")):
        return {"credential_format": "key prefix appears twice"}
    if suffix.lower() in {"", "example", "your-api-key", "your-key", "your_api_key", "replace-me"}:
        return {"credential_format": "empty or example value"}
    if key == os.environ.get("WHITECIRCLE_ENVIRONMENT_ID","").strip():
        return {"credential_format": "key and environment ID are identical"}
    try:
        with request("usage?period=30") as response:
            data = json.load(response)
    except HTTPError as error:
        policy_reason = None
        try:
            with request("policy/list") as response:
                policy_status = response.status
        except HTTPError as exc:
            policy_status = exc.code
            policy_reason = reason(exc)
        return {"usage_http_status": error.code, "policy_list_http_status": policy_status,
                "usage_reason": reason(error), "policy_reason": policy_reason,
                "key_format": {"wc-":"legacy US prefix", "wcus-":"US prefix", "wceu-":"EU prefix"}.get(prefix, "unrecognized"),
                "recognized_key_format": key_region is not None, "configured_region": region,
                "request_region": host_region, "environment_configured": bool(os.getenv("WHITECIRCLE_ENVIRONMENT_ID","").strip())}
    def counts(item):
        return {k: int(item[k]) for k in ("count","cost_micros")}
    return {"from": data["from"], "to": data["to"], "total_micros": data["total_micros"],
            "categories": {k: counts(data[k]) for k in ("message","tool","agent","function","reasoning") if k in data},
            "environment_id_configured": bool(os.environ.get("WHITECIRCLE_ENVIRONMENT_ID","").strip())}


@app.function(secrets=[modal.Secret.from_name("whitecircle-assay")], timeout=45, retries=0)
def usage():
    return get_usage()


@app.local_entrypoint()
def main():
    print(usage.remote())
