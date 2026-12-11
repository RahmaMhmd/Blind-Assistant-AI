import zipfile
from pathlib import Path
from PIL import Image
from router_bench.data import load_image, load_rows
from router_bench.inputs import pick_questions
from router_bench.parse import read_reply
from router_bench.score import answer_hit, percentile, score_row, summarize
from router_bench.settings import load_features, load_settings, system_prompt

CFG = load_settings()
FEATURES = list(load_features(CFG))
HEADER = "id,question,image_path,expected_action,expected_feature,expected_answers,safety_critical\n"

def write_csv(folder, lines):
    path = folder / "questions.csv"
    path.write_text(HEADER + "\n".join(lines) + "\n", encoding="utf-8")
    return path

def test_prompt_lists_every_feature():
    text = system_prompt(CFG)
    assert all(f"- {name}:" in text for name in FEATURES) and "<<" not in text

def test_smoke_features_exist():
    rows = load_rows(pick_questions({**CFG, "data": {**CFG["data"], "search_roots": []}}, Path.cwd()), CFG)
    assert rows and all(r.expected_feature in FEATURES for r in rows if r.expected_feature)

def test_reply_strict_and_wrapped():
    assert read_reply('{"action": "unknown"}', CFG["actions"], FEATURES, CFG)["json_strict"]
    wrapped = read_reply('```json\n{"action": "run_feature", "feature": "currency"}\n```',
                         CFG["actions"], FEATURES, CFG)
    assert wrapped["json_valid"] and not wrapped["json_strict"]

def test_reply_rejects_bad_feature_and_empty_answer():
    for raw in ['{"action": "run_feature", "feature": "fly"}', '{"action": "answer", "text": ""}', "no json"]:
        assert not read_reply(raw, CFG["actions"], FEATURES, CFG)["json_valid"]

def test_answer_hit_ignores_hamza_and_marks():
    assert answer_hit("الباب مَفتوح.", ["مفتوح"]) and answer_hit("أحمر", ["احمر"])
    assert not answer_hit("مقفول", ["مفتوح"])

def test_made_up_and_summary(tmp_path):
    rows = load_rows(write_csv(tmp_path, ["a,q,,unknown,,,yes", "b,q,,answer,,x|y,no"]), CFG)
    said = read_reply('{"action": "answer", "text": "y"}', CFG["actions"], FEATURES, CFG)
    first, second = score_row(rows[0], said, CFG), score_row(rows[1], said, CFG)
    assert first["made_up"] and first["safety_made_up"] and second["answer_hit"]
    table = [{**said, **first, "latency_ms": 10}, {**said, **second, "latency_ms": 30}]
    out = summarize(table, CFG)
    assert out["made_up"] == "1/1" and out["safety_made_up"] == "1/1" and out["answer_hit"] == "1/1" and out["p95_ms"] == 30

def test_feature_name_in_action_is_counted():
    nested = {**CFG, "reply_style": "nested"}
    reply = read_reply('{"action": "currency"}', CFG["actions"], FEATURES, nested)
    assert reply["feature_as_action"] and not reply["json_valid"]

def test_percentile_empty():
    assert percentile([], 95) == 0.0

def test_data_zip_and_image(tmp_path):
    Image.new("RGB", (2000, 1000)).save(tmp_path / "a.jpg")
    write_csv(tmp_path, ["a,q,a.jpg,unknown,,,no"])
    with zipfile.ZipFile(tmp_path / "router_data_x.zip", "w") as box:
        box.write(tmp_path / "questions.csv", "set/questions.csv")
        box.write(tmp_path / "a.jpg", "set/a.jpg")
    cfg = {**CFG, "data": {**CFG["data"], "search_roots": ["."]}}
    rows = load_rows(pick_questions(cfg, tmp_path), CFG)
    assert max(load_image(rows[0].image, CFG["image_max_side"]).size) == CFG["image_max_side"]

def test_unzipped_data_folder(tmp_path):
    folder = tmp_path / "router_data_vizwiz_en" / "set"
    folder.mkdir(parents=True)
    write_csv(folder, ["a,q,,unknown,,,no"])
    cfg = {**CFG, "data": {**CFG["data"], "search_roots": ["."]}}
    assert pick_questions(cfg, tmp_path) == folder / "questions.csv"

def test_report_pages(tmp_path):
    from router_bench.report import compare_html, mistakes_html, report_html
    folder = tmp_path / "vw-4b-half"
    folder.mkdir()
    (folder / "results.csv").write_text("id,question,raw_output,made_up\na,q<1,x,True\n", encoding="utf-8")
    summary = {"run": "vw-4b-half", "folder": str(folder), "p50_ms": 1, "p95_ms": 2, "peak_gb": 3,
               "load_seconds": 4, "gpus": ["T4"], "json_valid": "9/10", "action_ok": "5/10",
               "feature_ok": "0/0", "made_up": "1/4", "safety_made_up": "0/0", "answer_hit": "0/0"}
    (folder / "summary.json").write_text(__import__("json").dumps(summary), encoding="utf-8")
    page = report_html(summary)
    assert "Good JSON" in page and "Right feature" not in page
    assert "q&lt;1" in mistakes_html(summary) and "vw-4b-half" in compare_html(tmp_path)

def test_flat_reply_maps_feature_name_to_run_feature():
    flat = {**CFG, "reply_style": "flat"}
    reply = read_reply('{"action": "read_text"}', CFG["actions"], FEATURES, flat)
    assert reply["json_valid"] and reply["action"] == "run_feature" and reply["feature"] == "read_text"
    assert not read_reply('{"action": "fly"}', CFG["actions"], FEATURES, flat)["json_valid"]
