"""BFCL v3 AST scorer for the TOOLUSE check (CPU, stdlib only). A port of the Python-language path of the Berkeley Function Calling
Leaderboard checker at github.com/ShishirPatil/gorilla @ cd9429ccf3d4d04156affe883c495b3b047e6b64 (Apache-2.0; copyright the Gorilla /
BFCL authors), from these files (copies with sha256 in ../bfcl_raw/gh/):
  bfcl_eval/eval_checker/ast_eval/ast_checker.py      ast_checker, simple/multiple/parallel_no_order checkers, type/string/list/dict checks
  bfcl_eval/model_handler/local_inference/qwen_fc.py  QwenFCHandler._extract_tool_calls, decode_ast, _parse_query_response_prompting
  bfcl_eval/utils.py                                  is_function_calling_format_output, is_empty_output
  bfcl_eval/eval_checker/eval_runner.py               ast_file_runner (decode -> format check -> ast_checker), relevance_file_runner
Changes from the original, all behaviour-neutral for Python categories: Java/JavaScript branches dropped; convert_func_name is the identity
(QwenFC models keep dotted names; underscore_to_dot is False for them); result dicts trimmed to valid/error/error_type. Quirks are kept on
purpose: exact type() equality (bool is not int), int->float only where "float" is declared, one-level nested type check with the
is_variable fall-through, greedy matching in ground-truth order for parallel calls, `multiple` checks model_output[0] only, list values are
order-sensitive, strings are compared after standardize_string, and the decoder regex needs the exact "<tool_call>\\n...\\n</tool_call>".
test_scorer.py checks this port verdict-for-verdict against the original ast_checker.py source on ground truth plus mutations.
One addition: an exception raised inside ast_checker on a model output (none occurred in the tests) scores that item wrong with
error_type "checker_exception:<type>" and is counted in the diagnostics; BFCL's runner would abort the whole category instead.
Usage: import bfcl_ast; bfcl_ast.score_item(item, raw_generation) -> dict"""
import json
import re

PYTHON_TYPE_MAPPING = {"string": str, "integer": int, "float": float, "boolean": bool, "array": list, "tuple": list, "dict": dict, "any": str}
PYTHON_NESTED_TYPE_CHECK_LIST = ["array", "tuple"]
AST_CATEGORIES = ("simple", "multiple", "parallel", "parallel_multiple")


# ---------- decoding (QwenFCHandler + utils) ----------
def clean_response(raw):
    """QwenFCHandler._parse_query_response_prompting: the stored model response is the text after the last </think>."""
    if "</think>" in raw:
        return raw.split("</think>")[-1].lstrip("\n")
    return raw


def extract_tool_calls(input_string):
    matches = re.findall(r"<tool_call>\n(.*?)\n</tool_call>", input_string, re.DOTALL)
    result = []
    for match in matches:
        try:
            match = json.loads(match)
        except Exception:  # noqa: BLE001  (as the original: an unparsable block stays a string)
            pass
        result.append(match)
    return result


def decode_ast(result):
    """QwenFCHandler.decode_ast. May raise (missing "name"/"arguments", arguments not a dict, unhashable name)."""
    tool_calls = extract_tool_calls(result)
    if type(tool_calls) != list or any(type(item) != dict for item in tool_calls):  # noqa: E721
        return []
    return [{call["name"]: {k: v for k, v in call["arguments"].items()}} for call in tool_calls]


def is_function_calling_format_output(decoded_output):
    if type(decoded_output) != list:  # noqa: E721
        return False
    for item in decoded_output:
        if type(item) != dict:  # noqa: E721
            return False
        if len(item) != 1:
            return False
        if type(list(item.values())[0]) != dict:  # noqa: E721
            return False
    return True


def is_empty_output(decoded_output):
    if not is_function_calling_format_output(decoded_output):
        return True
    if len(decoded_output) == 0:
        return True
    if len(decoded_output) == 1 and len(decoded_output[0]) == 0:
        return True
    return False


# ---------- AST checker (Python path) ----------
def find_description(func_descriptions, name):
    if type(func_descriptions) == list:  # noqa: E721
        for func_description in func_descriptions:
            if func_description["name"] == name:
                return func_description
        return None
    return func_descriptions


def get_possible_answer_type(possible_answer):
    for answer in possible_answer:
        if answer != "":
            return type(answer)
    return None


def type_checker(param, value, possible_answer, expected_type_description, expected_type_converted, nested_type_converted):
    result = {"valid": True, "error": [], "is_variable": False, "error_type": "type_error:simple"}
    is_variable = False
    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None:
        if possible_answer_type != expected_type_converted:
            is_variable = True
    if type(value) == expected_type_converted:  # noqa: E721
        if nested_type_converted is None:
            result["is_variable"] = is_variable
            return result
        else:
            for possible_answer_item in possible_answer:
                flag = True
                if type(possible_answer_item) == list:  # noqa: E721
                    for value_item in value:
                        checker_result = type_checker(param, value_item, possible_answer_item, str(nested_type_converted),
                                                      nested_type_converted, None)
                        if not checker_result["valid"]:
                            flag = False
                            break
                if flag:
                    return {"valid": True, "error": [], "is_variable": is_variable}
            result["valid"] = False
            result["error"] = [f"Nested type checking failed for parameter {param!r}."]
            result["error_type"] = "type_error:nested"
    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None:
        if type(value) == possible_answer_type:  # noqa: E721
            result["is_variable"] = True
            return result
    result["valid"] = False
    result["error"].append(f"Incorrect type for parameter {param!r}. Expected type {expected_type_description}, got {type(value).__name__}.")
    result["error_type"] = "type_error:simple"
    return result


def standardize_string(input_string):
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", input_string).lower().replace("'", '"')


def string_checker(param, model_output, possible_answer):
    std_pa = [standardize_string(x) for x in possible_answer if type(x) == str]  # noqa: E721
    if standardize_string(model_output) not in std_pa:
        return {"valid": False, "error": [f"Invalid value for parameter {param!r}: {model_output!r}."], "error_type": "value_error:string"}
    return {"valid": True, "error": []}


def list_checker(param, model_output, possible_answer):
    std_out = list(model_output)
    for i in range(len(std_out)):
        if type(std_out[i]) == str:  # noqa: E721
            std_out[i] = standardize_string(model_output[i])
    std_pa = []
    for i in range(len(possible_answer)):
        std_pa.append([])
        for j in range(len(possible_answer[i])):
            if type(possible_answer[i][j]) == str:  # noqa: E721
                std_pa[i].append(standardize_string(possible_answer[i][j]))
            else:
                std_pa[i].append(possible_answer[i][j])
    if std_out not in std_pa:
        return {"valid": False, "error": [f"Invalid value for parameter {param!r}: {model_output!r}."], "error_type": "value_error:list/tuple"}
    return {"valid": True, "error": []}


def dict_checker(param, model_output, possible_answers):
    result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
    for i in range(len(possible_answers)):
        if possible_answers[i] == "":
            continue
        result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
        flag = True
        possible_answer = possible_answers[i]
        for key, value in model_output.items():
            if key not in possible_answer:
                result["valid"] = False
                result["error"].append(f"Unexpected dict key parameter: '{key}'.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break
            standardize_value = value
            if type(value) == str:  # noqa: E721
                standardize_value = standardize_string(value)
            std_pa = []
            for j in range(len(possible_answer[key])):
                if type(possible_answer[key][j]) == str:  # noqa: E721
                    std_pa.append(standardize_string(possible_answer[key][j]))
                else:
                    std_pa.append(possible_answer[key][j])
            if standardize_value not in std_pa:
                result["valid"] = False
                result["error"].append(f"Invalid value for parameter {key!r}: {value!r}.")
                result["error_type"] = "value_error:dict_value"
                flag = False
                break
        for key, value in possible_answer.items():
            if key not in model_output and "" not in value:
                result["valid"] = False
                result["error"].append(f"Missing dict key parameter: '{key}'.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def list_dict_checker(param, model_output, possible_answers):
    result = {"valid": False, "error": [], "error_type": "list_dict_checker:unclear"}
    for answer_index in range(len(possible_answers)):
        flag = True
        if len(model_output) != len(possible_answers[answer_index]):
            result["valid"] = False
            result["error"] = ["Wrong number of dictionaries in the list."]
            result["error_type"] = "value_error:list_dict_count"
            flag = False
            continue
        for dict_index in range(len(model_output)):
            result = dict_checker(param, model_output[dict_index], [possible_answers[answer_index][dict_index]])
            if not result["valid"]:
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def simple_function_checker(func_description, model_output, possible_answer):
    possible_answer = list(possible_answer.values())[0]
    func_name = func_description["name"]
    param_details = func_description["parameters"]["properties"]
    required_params = func_description["parameters"]["required"]
    result = {"valid": True, "error": [], "error_type": "simple_function_checker:unclear"}
    if func_name not in model_output:
        return {"valid": False, "error": [f"Function name {func_name!r} not found in model output."],
                "error_type": "simple_function_checker:wrong_func_name"}
    model_params = model_output[func_name]
    for param in required_params:
        if param not in model_params:
            return {"valid": False, "error": [f"Missing required parameter: {param!r}."], "error_type": "simple_function_checker:missing_required"}
    for param, value in model_params.items():
        if param not in param_details or param not in possible_answer:
            return {"valid": False, "error": [f"Unexpected parameter: {param!r}."], "error_type": "simple_function_checker:unexpected_param"}
        expected_type_description = param_details[param]["type"]
        nested_type_converted = None
        expected_type_converted = PYTHON_TYPE_MAPPING[expected_type_description]
        if expected_type_description in PYTHON_NESTED_TYPE_CHECK_LIST:
            nested_type = param_details[param]["items"]["type"]
            nested_type_converted = PYTHON_TYPE_MAPPING[nested_type]
        if expected_type_description == "tuple" and type(value) == tuple:  # noqa: E721
            value = list(value)
        if expected_type_description == "float" and type(value) == int:  # noqa: E721
            value = float(value)
        tcr = type_checker(param, value, possible_answer[param], expected_type_description, expected_type_converted, nested_type_converted)
        is_variable = tcr["is_variable"]
        if not tcr["valid"]:
            return tcr
        if not is_variable:
            if expected_type_converted == dict:
                result = dict_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue
            elif expected_type_converted == list and nested_type_converted == dict:
                result = list_dict_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue
            elif expected_type_converted == str:
                result = string_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue
            elif expected_type_converted == list:
                result = list_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue
        if value not in possible_answer[param]:
            return {"valid": False, "error": [f"Invalid value for parameter {param!r}: {value!r}."], "error_type": "value_error:others"}
    for param in possible_answer:
        if param not in model_params and "" not in possible_answer[param]:
            return {"valid": False, "error": [f"Optional parameter {param!r} not provided and not marked as optional."],
                    "error_type": "simple_function_checker:missing_optional"}
    return result


def parallel_function_checker_no_order(func_descriptions, model_output, possible_answers):
    if len(model_output) != len(possible_answers):
        return {"valid": False, "error": ["Wrong number of functions."], "error_type": "parallel_function_checker_no_order:wrong_count"}
    matched_indices = []
    for i in range(len(possible_answers)):
        func_name_expected = list(possible_answers[i].keys())[0]
        func_description = find_description(func_descriptions, func_name_expected)
        result = None
        for index in range(len(model_output)):
            if index in matched_indices:
                continue
            result = simple_function_checker(func_description, model_output[index], possible_answers[i])
            if result["valid"]:
                matched_indices.append(index)
                break
        if not result["valid"]:
            return {"valid": False, "error": [f"Could not find a matching function for index {i} of possible answers."],
                    "error_type": "parallel_function_checker_no_order:cannot_find_match"}
    return {"valid": True, "error": []}


def multiple_function_checker(func_descriptions, model_output, possible_answers):
    if len(model_output) != len(possible_answers):
        return {"valid": False, "error": ["Wrong number of functions."], "error_type": "multiple_function_checker:wrong_count"}
    func_name_expected = list(possible_answers[0].keys())[0]
    func_description = find_description(func_descriptions, func_name_expected)
    return simple_function_checker(func_description, model_output[0], possible_answers[0])


def ast_checker(func_description, model_output, possible_answer, test_category):
    if "parallel" in test_category:
        return parallel_function_checker_no_order(func_description, model_output, possible_answer)
    elif "multiple" in test_category:
        return multiple_function_checker(func_description, model_output, possible_answer)
    else:
        if len(model_output) != 1:
            return {"valid": False, "error": ["Wrong number of functions."], "error_type": "simple_function_checker:wrong_count"}
        return simple_function_checker(func_description[0], model_output[0], possible_answer[0])


# ---------- per-item scoring (eval_runner logic) ----------
def diagnostics(raw):
    cleaned = clean_response(raw)
    d = {"has_tool_call_tag": "<tool_call>" in cleaned, "n_tool_call_blocks": len(extract_tool_calls(cleaned)),
         "think_tag": ("<think>" in raw) or ("</think>" in raw)}
    # a JSON object in the text with no <tool_call> tag at all (e.g. a bare JSON action)
    bare = False
    if not d["has_tool_call_tag"]:
        dec = json.JSONDecoder()
        for m in re.finditer(r"\{", cleaned):
            try:
                obj, _ = dec.raw_decode(cleaned[m.start():])
            except ValueError:
                continue
            if isinstance(obj, dict):
                bare = True
                break
    d["bare_json_no_tag"] = bare
    return d


def score_item(item, raw):
    """item: a row of items/bfcl_tooluse.jsonl; raw: the decoded generation (special tokens kept, eos removed).
    Returns {"correct": 0/1, "error_type": str|None, **diagnostics}."""
    cat = item["category"]
    cleaned = clean_response(raw)
    out = diagnostics(raw)
    if cat == "irrelevance":
        try:
            decoded = decode_ast(cleaned)
            contain = not is_empty_output(decoded)
        except Exception:  # noqa: BLE001
            contain = False
        out.update(correct=int(not contain), error_type=None if not contain else "irrelevance_error:decoder_success")
        return out
    assert cat in AST_CATEGORIES, cat
    try:
        decoded = decode_ast(cleaned)
    except Exception:  # noqa: BLE001
        out.update(correct=0, error_type="ast_decoder:decoder_failed")
        return out
    if not is_function_calling_format_output(decoded):
        out.update(correct=0, error_type="ast_decoder:decoder_wrong_output_format")
        return out
    try:
        res = ast_checker(item["functions"], decoded, item["ground_truth"], cat)
    except Exception as e:  # noqa: BLE001  (pre-stated: the item scores wrong; BFCL's runner would abort instead)
        out.update(correct=0, error_type=f"checker_exception:{type(e).__name__}")
        return out
    out.update(correct=int(bool(res["valid"])), error_type=None if res["valid"] else res["error_type"])
    return out
