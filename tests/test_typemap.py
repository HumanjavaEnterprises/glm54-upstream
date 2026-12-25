import importlib.util, json, pathlib, re, sys
R = pathlib.Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("tm", R / "build/tools/make-typemap.py"); tm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tm)
CFG = json.load(open(R / "tests/config-glm54.json"))
def test_loop_layers_get_the_loop_types():
    rows = {n: t for n, t, _, _ in tm.plan(CFG, ("IQ3_XXS", "IQ3_XXS"), ("IQ2_XS", "IQ3_XXS"))}
    assert [rows[f"blk.{i}.ffn_up_exps.weight"] for i in (3, 25, 26, 53, 54, 77)] == ["IQ2_XS", "IQ2_XS", "IQ3_XXS", "IQ3_XXS", "IQ2_XS", "IQ2_XS"]
def test_parameter_count_is_the_published_one():
    n = sum(r[2] for r in tm.plan(CFG, ("IQ3_XXS",) * 2, ("IQ2_XS", "IQ3_XXS")))
    assert 735e9 < n < 754e9   # 754B includes the MTP block and vision tower, which are not converted
