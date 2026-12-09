"""Pinned Week 2 inputs and resumable inference through the Week 1 controller."""
from hashlib import file_digest
from pathlib import Path

from checked_io import save
import common
from controller import generate
from generate import policy_for
from joint_coverage import JointMenus
from stage11_enroll import OUT as WEEK1, read
from stage12_run import ADAPTER, DEV, LIMITS, certify, recount as recount_week1

OUT = WEEK1.parent / "physbrick_week2_run_20261208"
BASE = OUT / "stage20_base"
GT = OUT / "stage20_gt_allroots"
HARVEST = OUT / "stage21_harvest"
FIT = OUT / "stage22_train"
EVAL = OUT / "stage23_eval"
RETRIEVAL = OUT / "stage24_retrieval"
TABLE = WEEK1 / "stage13_attachments/expanded_attachment_table.json"
PROFILES = WEEK1 / "stage13_attachments/expanded_joint_profiles.json"
FIT_SOURCE = WEEK1 / "stage13_attachments/fit_audit.json"
EXCLUSION = WEEK1 / "cohort/train_exclusion_inputs.json"
IDENTITY = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
REFERENCE_MODELS = ("bricknet_sft", "ordinary_sft_merged")


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def model_paths():
    return [Path(common.N.local_model(common.live.ROOT, repo)) for repo in common.N.MODELS]


def reference_files(name):
    assert name in REFERENCE_MODELS
    folders = model_paths()
    if name == "ordinary_sft_merged":
        folders.append(ADAPTER)
    return [
        path for folder in folders for path in sorted(folder.iterdir())
        if path.is_file() and path.suffix in (".json", ".safetensors")
    ]


def decision():
    choice = read(BASE / "decision.json")
    assert choice["m_ref"] in REFERENCE_MODELS
    return choice


def require_reference():
    choice = decision()
    assert choice["reference_files"] == {str(path): fingerprint(path)
                                          for path in reference_files(choice["m_ref"])}
    return choice["m_ref"]


def tokenizer_only():
    return common.N.AutoTokenizer.from_pretrained(model_paths()[0], local_files_only=True)


def load_model(reference, adapter=None):
    from peft import PeftModel

    assert reference in REFERENCE_MODELS
    model, tokenizer = common.decoder()
    if reference == "ordinary_sft_merged":
        model = PeftModel.from_pretrained(model, ADAPTER, local_files_only=True).merge_and_unload().eval()
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True).eval()
    return model, tokenizer


def jsonl(path):
    import json
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def save_rows(path, rows):
    import json
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(path)


def register(root, cohort, arms, reference, *, resume=False, extra_files=()):
    paths = [cohort, TABLE, PROFILES, *extra_files]
    if reference == "ordinary_sft_merged":
        paths.append(ADAPTER / "adapter_model.safetensors")
    config = dict(reference=reference, arms={k: list(v) for k, v in arms.items()},
                  seeds=[0, 1], limits=LIMITS, full_slates=True, record_draws=True,
                  input_sha256={str(p): fingerprint(p) for p in paths})
    if resume and (root / "registration.json").is_file():
        assert read(root / "registration.json") == config
        assert read(root / "dev_cohort.json") == read(cohort)
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(root / "dev_cohort.json", read(cohort))
        save(root / "registration.json", config)


def endpoint_path(root, arm, case, seed):
    return root / "memory_pilot" / arm / str(seed) / f"{case['id']}.json"


def recount(row):
    memory = [entry for menu in row["menus"] if menu["mode"] == "checked_memory"
              for entry in menu["attempts"]]
    if not memory:
        recount_week1(row)
        return
    # Account for retrieval receipts and lift forwards outside the Week 1 native slate ledger.
    checks = [receipt for entry in memory for receipt in entry.get("checks", ())]
    lift_calls = sum(len(entry.get("lift", ())) for entry in memory)
    shadow = dict(row, model_calls=row["model_calls"] - lift_calls,
                  trace=[*row["trace"], {"steps": checks}])
    recount_week1(shadow)


def load_endpoint(path, case, seed):
    row = read(path)
    assert (row["family"], row["caption"], row["seed"]) == (case["family"], case["caption"], seed)
    recount(row)
    if len(row["replay"]) != row["depth"]:
        raise ValueError(f"Incomplete replay receipts in {path}")
    if row["depth"]:
        assert path.with_suffix(".ldr").is_file()
        assert row["offline_audit"]["status"] == "PASS"
        assert all(r.get("load", {}).get("status") == "PASS" for r in row["replay"])
    else:
        assert not path.with_suffix(".ldr").exists() and row["offline_audit"]["status"] == "EMPTY"
    return row


def run_generation(root, model, tokenizer, arms, *, adapter=None, bank=None):
    cases = read(root / "dev_cohort.json")["cases"]
    table = read(TABLE)
    pair_menu = JointMenus(read(PROFILES)).get
    deck = list(arms.items())
    for index, case in enumerate(cases):
        for seed in (0, 1):
            offset = (index * 2 + seed) % len(deck)
            for arm, (mode, width) in deck[offset:] + deck[:offset]:
                path = endpoint_path(root, arm, case, seed)
                if path.exists():
                    row = load_endpoint(path, case, seed)
                    assert (row["arm"], row["queue_limit"], row["adapter"]) == (arm, width, adapter)
                    continue
                native_first = mode != "native"
                draft, menu, pending = policy_for(model, tokenizer, mode, table, bank or {}, seed,
                                                  pair_menu=pair_menu, native_first=native_first)
                state, result = generate(case["caption"], draft, policy=menu, seed=seed, mechanics=True,
                                         root_select=native_first, pending_requirement=pending,
                                         queue_limit=width, record_draws=True, full_slates=True, **LIMITS)
                result.update(caption=case["caption"], family=case["family"], seed=seed, arm=arm,
                              queue_limit=width, adapter=adapter, root_select=native_first, mechanics_online=True)
                recount(result)
                certify(path, state, result, True)
                print(root.name, arm, case["id"], seed, result["depth"], result["stop"],
                      round(result["seconds"], 3), flush=True)


def token_ids(tokenizer, caption, prefix, action="", *, eos=False):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prompt = encode(caption) + [encode("\n")[0]] + encode(prefix)
    target = [tokenizer.eos_token_id] if eos else encode(action)
    return prompt, target


def stable_boundary(tokenizer, prefix, action):
    frozen = tokenizer.encode(prefix, add_special_tokens=False)
    return tokenizer.encode(prefix + action, add_special_tokens=False)[:len(frozen)] == frozen
