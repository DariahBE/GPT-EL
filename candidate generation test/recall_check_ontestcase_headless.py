# %%
import json
import csv
import sys
from tqdm import tqdm
import time
import numpy as np

sys.path.append("../")
import matplotlib.pyplot as plt

from gpt_entity_linkerV1 import CandidateIndex as CandidateIndexV1
from gpt_entity_linkerV2 import CandidateIndex as CandidateIndexV2
from gpt_entity_linkerV3 import CandidateIndex as CandidateIndexV3
from gpt_entity_linkerV4 import CandidateIndex as CandidateIndexV4
from gpt_entity_linkerV5 import CandidateIndex as CandidateIndexV5


# %%
STORE_PLOTS = True
REDO_ALL = False
# PLOT_JOBS = ['V1', 'V1e', 'V2', 'V2e', 'V3', 'V3e', 'V4', 'V4e', 'V4_bert', 'V4e_bert']
# PLOT_JOBS = ['V4', 'V4e', 'V4_bert', 'V4e_bert']
PLOT_JOBS = ['V5', 'V5e']
PLOTPATH = "/home/pricie/frederic/GPT_EL/candidate generation test/plots"

# %%
basefile = "../entities_roman_base.json"
extended = "../entities_roman.json"

data = json.load(open(basefile, "r"))      #dataset before extending with GREEK and ANCIENT GREEK (el, grc) aliases
qids = [d["entity_id"].strip() for d in data]

# %%
def should_merge(prev_token: str, curr_token: str) -> bool:
    t1 = prev_token.strip().strip('"')
    t2 = curr_token.strip().strip('"')
    if not t1 or not t2:
        return False
    is_abbreviation = t1.endswith(".") or (len(t1) == 1 and t1.isalpha())
    first_3_different = t1[:3].lower() != t2[:3].lower()
    return is_abbreviation or first_3_different


def get_merged_dataset(filepath: str) -> list[dict]:
    merged_rows = []
    current = None
    last_token = None

    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for raw_row in reader:
            row = {k: v.strip('"') for k, v in raw_row.items()}

            if current is None:
                current = row
                last_token = row["token"]
                continue

            same_ref = current["reference"] == row["reference"]
            same_entity = current["Wikidata_id"] == row["Wikidata_id"]

            if same_ref and same_entity and should_merge(last_token, row["token"]):
                current["token"] = f"{current['token']} {row['token']}"
                last_token = row["token"]
            else:
                merged_rows.append(current)
                current = row
                last_token = row["token"]

        if current is not None:
            merged_rows.append(current)

    return merged_rows

# OLD datasystem: 
# gold_data = csv.DictReader(open("linked_attestation_dataset.tab", "r"), delimiter="\t")

#NEW datasystem: superficial merge logic of consecutive rows. 
#keep backward compatbility with old names - we're just overloading the name. 
gold_data = get_merged_dataset("linked_attestation_dataset.tab")

# %%
names = [row["token"] for row in gold_data]

# %%
for n in names: 
    if len(n) < 2: 
        print(f"Short token: {n}")   #to discuss: short tokens??
    else: 
        if n.strip()[1] == '.': 
            print(n)

# %%
for row in gold_data:
    print(row["token"], row["Wikidata_id"])
    break

# %%
testcases = set()
missing = 0

for row in gold_data:
    # print(row)
    mention = row["token"]
    target_qid = row["Wikidata_id"].strip()
    if target_qid not in qids:
        missing +=1
        # print(f"Missing target QID: {target_qid} for mention: {mention}")
    else: 
        # print(mention, target_qid)
        testcases.add((mention, target_qid))

# %%
len(testcases), missing

# %% [markdown]
# 4568 unique entities are part of entities_roman.json! 1065 mentions are not in there - does not mean 1065 distinct entities are missing. 

# %% [markdown]
# ## start experimenting
# 

# %%
if 'V1' in PLOT_JOBS:
    indexV1 = CandidateIndexV1(basefile)
else: 
    print('skipping indexV1')
if 'V1e' in PLOT_JOBS:
    indexV1E = CandidateIndexV1(extended)
else:
    print('skipping indexV1E')

# 'V1', 'V1e', 'V2', 'V2e', 'V3', 'V3e', 'V4', 'V4e', 'V4_bert', 'V4e_bert'
if 'V2' in PLOT_JOBS:
    indexV2 = CandidateIndexV2(basefile)
else:
    print('skipping indexV2')
if 'V2e' in PLOT_JOBS:
    indexV2E = CandidateIndexV2(extended)
else:
    print('skipping indexV2e')

if 'V3' in PLOT_JOBS:
    indexV3 = CandidateIndexV3(basefile)
else:
    print('skipping indexV3')
if 'V3e' in PLOT_JOBS:
    indexV3E = CandidateIndexV3(extended)
    print('skipping indexV3e')
else:
    print('skipping indexV3e')
if 'V4' in PLOT_JOBS:
    indexV4 = CandidateIndexV4(basefile)
else:
    print('skipping indexV4')
if 'V4e' in PLOT_JOBS:
    indexV4E = CandidateIndexV4(extended)
else:
    print('skipping indexV4e')
if 'V4_bert' in PLOT_JOBS:
    indexV4_bertk = CandidateIndexV4(basefile, enable_bert_index=True)
else:
    print('skipping indexV4bert')
if 'V4e_bert' in PLOT_JOBS:
    indexV4E_bertk = CandidateIndexV4(extended, enable_bert_index=True)
else:
    print('skipping indexV4Ebert')
if 'V5' in PLOT_JOBS:
    indexV5 = CandidateIndexV5(basefile)
else:
    print('skipping indexV5')
if 'V5e' in PLOT_JOBS:
    indexV5E = CandidateIndexV5(extended)   
else:
    print('skipping indexV5e')

num_candidates = [3, 5, 10, 20, 30, 64]


# %%
def plot_scorecard(scorecard, title):
    if scorecard is None:
        return

    plt.figure()
    recalls = [val["found"] / (val["found"] + val["missed"]) * 100 for val in scorecard.values()]

    ks = [str(k) for k in scorecard.keys()]
    bars = plt.bar(ks, recalls, width=0.5)

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1.5,
            f"{height:.1f}%",
            ha="center",
        )

    plt.title(title)
    plt.xlabel("Candidate count")
    plt.ylabel("Recall (%)")
    plt.ylim(0, 105)
    plt.tight_layout()
    if STORE_PLOTS:
        save_figure(plt, PLOTPATH, title)
    plt.show()
    plt.close()


def simulate_recall_job(indexclass, testcases, num_candidates, bertk=0, bert_after_rerank=False):
    scorecard = {topk: {"total": 0, "found": 0, "missed": 0} for topk in num_candidates}
    timings = {topk: [] for topk in num_candidates} #track ms
    failures = {topk: [] for topk in num_candidates} #track failures
    lengths = {topk: [] for topk in num_candidates} # actual candidate pool

    for job in tqdm(testcases):
        mention, target_qid = job
        for topk in num_candidates:
            timingstart = time.time()
            if bertk < 0:
                candidates = indexclass.find_candidates(mention, top_k=topk, bertk = bertk, bert_after_rerank = bert_after_rerank)
            else:    
                candidates = indexclass.find_candidates(mention, top_k=topk)
            timingend = time.time()
            candidate_qids = [c.entity_id for c in candidates]
            timings[topk].append((timingend - timingstart) * 1000) # convert to ms
            lengths[topk].append(len(candidate_qids))
            if target_qid not in candidate_qids:
                scorecard[topk]["missed"] += 1
                failures[topk].append((mention, target_qid))
            else:
                scorecard[topk]["found"] += 1
            scorecard[topk]["total"] += 1

    return scorecard, timings, failures, lengths

def plot_timings(timings, title):
    avg_timings = {k: sum(v) / len(v) for k, v in timings.items()}

    ks = [str(k) for k in avg_timings.keys()]
    values = list(avg_timings.values())

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(ks, values, width=0.4)

    max_val = max(values) if values else 1.0
    ax.set_ylim(0, max_val * 1.15)

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + (max_val * 0.02),
            f"{height:.6f} ms",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title(title)
    ax.set_xlabel("Candidate count")
    ax.set_ylabel("Average retrieval time (ms)")
    plt.tight_layout()
    if STORE_PLOTS:
        save_figure(plt, PLOTPATH, title)
    plt.show()
    plt.close()

# %%
if 'V1' in PLOT_JOBS:
    V1_scorecard, V1_timings, V1_failures, V1_lengths = simulate_recall_job(indexV1, testcases, num_candidates)
if 'V1e' in PLOT_JOBS:
    V1_scorecardE, V1_timingsE, V1_failuresE, V1_lengthsE = simulate_recall_job(indexV1E, testcases, num_candidates)

# %%
if 'V2' in PLOT_JOBS:
    V2_scorecard, V2_timings, V2_failures, V2_lengths = simulate_recall_job(indexV2, testcases, num_candidates)
if 'V2e' in PLOT_JOBS:
    V2_scorecardE, V2_timingsE, V2_failuresE, V2_lengthsE = simulate_recall_job(indexV2E, testcases, num_candidates)

# %%
if 'V3' in PLOT_JOBS:
    V3_scorecard, V3_timings, V3_failures, V3_lengths = simulate_recall_job(indexV3, testcases, num_candidates)
if 'V3e' in PLOT_JOBS:
    V3_scorecardE, V3_timingsE, V3_failuresE, V3_lengthsE = simulate_recall_job(indexV3E, testcases, num_candidates)


# %%
if 'V4' in PLOT_JOBS:
    V4_scorecard, V4_timings, V4_failures, V4_lengths = simulate_recall_job(indexV4, testcases, num_candidates)
if 'V4e' in PLOT_JOBS:
    V4_scorecardE, V4_timingsE, V4_failuresE, V4_lengthsE = simulate_recall_job(indexV4E, testcases, num_candidates)


# %%
if 'V4_bert' in PLOT_JOBS:
    V4_scorecard_bertk, V4_timings_bertk, V4_failures_bertk, V4_lengths_bertk = simulate_recall_job(indexV4_bertk, testcases, num_candidates, bertk = 20, bert_after_rerank=True)
if 'V4e_bert' in PLOT_JOBS:
    V4_scorecardE_bertk, V4_timingsE_bertk, V4_failuresE_bertk, V4_lengthsE_bertk = simulate_recall_job(indexV4E_bertk, testcases, num_candidates, bertk = 20, bert_after_rerank=True)

# %%
if 'V5' in PLOT_JOBS:
    V5_scorecard, V5_timings, V5_failures, V5_lengths = simulate_recall_job(indexV5, testcases, num_candidates)
if 'V5e' in PLOT_JOBS:
    V5_scorecardE, V5_timingsE, V5_failuresE, V5_lengthsE = simulate_recall_job(indexV5E, testcases, num_candidates)


# %%
import re
from pathlib import Path
def save_figure(plt, location, name): 
    """Saves the current matplotlib figure to the given location.

    Sanitizes the name to lowercase, replaces spaces/special characters
    with underscores, and ensures the target directory exists.
    """
    # Normalize name to lowercase, replace non-alphanumeric chars with underscores
    clean_name = re.sub(r"[^\w\-]+", "_", name.strip().lower()).strip("_")
    filename = f"{clean_name}.png"

    output_dir = Path(location)
    output_dir.mkdir(parents=True, exist_ok=True)

    file_path = output_dir / filename
    plt.savefig(file_path, bbox_inches="tight", dpi=300)
    print(f"Figure saved to: {file_path}")


def length_reporter(lengths, title_template="Model Overview (k={k})"):
    """Plots all `k` distributions for a given model in a single unified figure.

    Left column: Boxplot with annotated stats.
    Right column: Histogram showing distribution with mean/median lines.
    """
    if lengths is None:
        return

    items = list(lengths.items())
    num_k = len(items)

    if num_k == 0:
        print("No data provided.")
        return

    fig, axes = plt.subplots(
        nrows=num_k,
        ncols=2,
        figsize=(12, 3.5 * num_k),
        gridspec_kw={"width_ratios": [1, 2]},
        squeeze=False,
    )

    for i, (k, v) in enumerate(items):
        v = np.asarray(v)
        ax_box = axes[i, 0]
        ax_hist = axes[i, 1]

        if len(v) == 0:
            ax_box.text(
                0.5,
                0.5,
                f"k={k}: No Data",
                ha="center",
                va="center",
                transform=ax_box.transAxes,
            )
            ax_hist.text(
                0.5,
                0.5,
                f"k={k}: No Data",
                ha="center",
                va="center",
                transform=ax_hist.transAxes,
            )
            continue

        mean_val = np.mean(v)
        median_val = np.median(v)
        min_val = np.min(v)
        max_val = np.max(v)

        ax_box.boxplot(
            v,
            vert=True,
            patch_artist=True,
            showmeans=True,
            meanline=True,
            boxprops=dict(facecolor="#cce5ff", color="#1f77b4"),
            medianprops=dict(color="orange", linewidth=2),
            meanprops=dict(color="red", linestyle="--", linewidth=2),
        )
        ax_box.set_title(f"Boxplot: k = {k}", fontsize=11, fontweight="bold")
        ax_box.set_ylabel("Length")
        ax_box.set_xticks([1])
        ax_box.set_xticklabels([f"k = {k}"])

        stats_text = (
            f"Mean: {mean_val:.2f}\n"
            f"Median: {median_val:.2f}\n"
            f"Min: {min_val:.2f}\n"
            f"Max: {max_val:.2f}"
        )
        ax_box.text(
            1.15,
            0.5,
            stats_text,
            transform=ax_box.get_xaxis_transform(),
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="#f9f9f9",
                edgecolor="#cccccc",
                alpha=0.9,
            ),
            fontsize=8.5,
        )

        ax_hist.hist(
            v, bins="auto", color="#1f77b4", edgecolor="white", alpha=0.75
        )
        ax_hist.axvline(
            mean_val,
            color="red",
            linestyle="--",
            linewidth=1.8,
            label=f"Mean: {mean_val:.2f}",
        )
        ax_hist.axvline(
            median_val,
            color="orange",
            linestyle="-",
            linewidth=1.8,
            label=f"Median: {median_val:.2f}",
        )

        titlestring = title_template.format(k=k)
        ax_hist.set_title(
            titlestring, fontsize=11, fontweight="bold"
        )
        ax_hist.set_xlabel("Length")
        ax_hist.set_ylabel("Count")
        ax_hist.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    if STORE_PLOTS:
        save_figure(plt, PLOTPATH, titlestring)
    plt.show()
    plt.close()


length_reporter(V1_lengths, title_template="V1 Model - Max {k}") if globals().get("V1_lengths") else print("pass")
length_reporter(V1_lengthsE, title_template="V1 Model (extended json) - Max {k}") if globals().get("V1_lengthsE") else print("pass")

length_reporter(V2_lengths, title_template="V2 Model - Max {k}") if globals().get("V2_lengths") else print("pass")
length_reporter(V2_lengthsE, title_template="V2 Model (extended json) - Max {k}") if globals().get("V2_lengthsE") else print("pass")

length_reporter(V3_lengths, title_template="V3 Model - Max {k}") if globals().get("V3_lengths") else print("pass")
length_reporter(V3_lengthsE, title_template="V3 Model (extended json) - Max {k}") if globals().get("V3_lengthsE") else print("pass")

length_reporter(V4_lengths, title_template="V4 Model - Max {k}") if globals().get("V4_lengths") else print("pass")
length_reporter(V4_lengthsE, title_template="V4 Model (extended json) - Max {k}") if globals().get("V4_lengthsE") else print("pass")

length_reporter(V4_lengths_bertk, title_template="V4 Model + bertk20+after - Max {k}") if globals().get("V4_lengths_bertk") else print("pass")
length_reporter(V4_lengthsE_bertk, title_template="V4 Model + bertk20+after (extended json) - Max {k}") if globals().get("V4_lengthsE_bertk") else print("pass")

length_reporter(V5_lengths, title_template="V5 Model - Max {k}") if globals().get("V5_lengths") else print("pass")
length_reporter(V5_lengthsE, title_template="V5 Model (extended json) - Max {k}") if globals().get("V5_lengthsE") else print("pass")

# %%
plot_scorecard(V1_scorecard, "Candidate recall per top-k values for V1") if globals().get("V1_scorecard") else print("pass")
plot_timings(V1_timings, "Candidate retrieval timings per top-k values for V1") if globals().get("V1_timings") else print("pass")

plot_scorecard(V1_scorecardE, "Candidate recall per top-k values for V1 - extended surfaceforms") if globals().get("V1_scorecardE") else print("pass")
plot_timings(V1_timingsE, "Candidate retrieval timings per top-k values for V1 - extended surfaceforms") if globals().get("V1_timingsE") else print("pass")

# %%
plot_scorecard(V2_scorecard, "Candidate recall per top-k values for V2") if globals().get("V2_scorecard") else print("pass")
plot_timings(V2_timings, "Candidate retrieval timings per top-k values for V2") if globals().get("V2_timings") else print("pass")

plot_scorecard(V2_scorecardE, "Candidate recall per top-k values for V2 - extended surfaceforms") if globals().get("V2_scorecardE") else print("pass")
plot_timings(V2_timingsE, "Candidate retrieval timings per top-k values for V2 - extended surfaceforms") if globals().get("V2_timingsE") else print("pass")

# %%
plot_scorecard(V3_scorecard, "Candidate recall per top-k values for V3") if globals().get("V3_scorecard") else print("pass")
plot_timings(V3_timings, "Candidate retrieval timings per top-k values for V3") if globals().get("V3_timings") else print("pass")

plot_scorecard(V3_scorecardE, "Candidate recall per top-k values for V3 - extended surfaceforms") if globals().get("V3_scorecardE") else print("pass")
plot_timings(V3_timingsE, "Candidate retrieval timings per top-k values for V3 - extended surfaceforms") if globals().get("V3_timingsE") else print("pass")

# %%
plot_scorecard(V4_scorecard, "Candidate recall per top-k values for V4") if globals().get("V4_scorecard") else print("pass")
plot_timings(V4_timings, "Candidate retrieval timings per top-k values for V4") if globals().get("V4_timings") else print("pass")

plot_scorecard(V4_scorecardE, "Candidate recall per top-k values for V4 - extended surfaceforms") if globals().get("V4_scorecardE") else print("pass")
plot_timings(V4_timingsE, "Candidate retrieval timings per top-k values for V4 - extended surfaceforms") if globals().get("V4_timingsE") else print("pass")

# %%
plot_scorecard(V4_scorecard_bertk, "Candidate recall per top-k values for V4 bertk20") if globals().get("V4_scorecard_bertk") else print("pass")
plot_timings(V4_timings_bertk, "Candidate retrieval timings per top-k values for V4 bertk20") if globals().get("V4_timings_bertk") else print("pass")

plot_scorecard(V4_scorecardE_bertk, "Candidate recall per top-k values for V4 bertk20 - extended surfaceforms") if globals().get("V4_scorecardE_bertk") else print("pass")
plot_timings(V4_timings_bertk, "Candidate retrieval timings per top-k values for V4 bertk20 - extended surfaceforms") if globals().get("V4_timings_bertk") else print("pass")

# %%
plot_scorecard(V5_scorecard, "Candidate recall per top-k values for V5") if globals().get("V5_scorecard") else print("pass")
plot_timings(V5_timings, "Candidate retrieval timings per top-k values for V5") if globals().get("V5_timings") else print("pass")

plot_scorecard(V5_scorecardE, "Candidate recall per top-k values for V5 - extended surfaceforms") if globals().get("V5_scorecardE") else print("pass")
plot_timings(V5_timingsE, "Candidate retrieval timings per top-k values for V5 - extended surfaceforms") if globals().get("V5_timingsE") else print("pass")
