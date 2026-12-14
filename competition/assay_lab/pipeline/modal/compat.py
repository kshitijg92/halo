"""transformers 5.x compatibility for the unchanged runners (Stage 1 AMENDMENT1): apply_chat_template(tokenize=True) returns a token list
(return_dict=False), as in transformers 4.57.3 used locally. Rendered text is unaffected."""


def _compat(tok):
    orig_act = tok.apply_chat_template

    def act(conversation, *a, **k):
        if k.get("tokenize", True) and "return_dict" not in k:
            k["return_dict"] = False
        return orig_act(conversation, *a, **k)
    tok.apply_chat_template = act
    return tok
